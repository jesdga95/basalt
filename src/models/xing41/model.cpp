// src/models/xing41/model.cpp - loads a Xing4.1-Flash pack onto 1 GPU, peer GPUs, or 2 split GPUs and creates one session.
#include "models/xing41/model.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/card_link.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/log.hpp"
#include "basalt/model/pack_json.hpp"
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
constexpr int kFetchScratchBlobs = 12;              // non-evicting PCIe fetch scratch (auto-scales to 1-2 banks)
constexpr uint64_t kFetchScratchReserve = 256ull << 20;
constexpr int kAdmitUses = 2;
constexpr int kClaimsPerRow = 128;
constexpr int kVictimHalfLife = 256;
constexpr int kAdmitMargin = 2;

}  // namespace

XingModel::~XingModel() {
    // Release tiers before freeing pinned host buffers they write into.
    for (int c = 0; c < 2; ++c) {
        if (tier_[c]) {
            const core::OnDevice here(card_dev_[c]);
            tier_[c].reset();
        }
    }
    split_pool_.reset();
    for (int c = 0; c < 2; ++c) {
        if (d_rope_step_[c]) {
            const core::OnDevice here(card_dev_[c]);
            cudaFree(d_rope_step_[c]);
            d_rope_step_[c] = nullptr;
        }
    }
    for (auto& [name, t] : dev_) {
        if (t.ptr) {
            const core::OnDevice here(t.device);
            cudaFree(t.ptr);
        }
    }
    for (int c = 0; c < 2; ++c) {
        if (h_rows_[c]) cudaFreeHost(h_rows_[c]);
        if (h_act_[c]) cudaFreeHost(h_act_[c]);
    }
    if (read_fd_ >= 0) platform::close_fd(read_fd_);
}

model::PeerHooks* XingModel::peer() const { return cut_ > 0 ? nullptr : tier_[0].get(); }

std::string XingModel::gpu_report(int card) const {
    if (card < 0) return {};
    if (cut_ > 0) return split_report((size_t) card);
    auto* p = peer();
    return p ? p->peer_report((size_t) card) : std::string();
}

const DevTensor* XingModel::tensor(const std::string& name) const {
    auto it = dev_.find(name);
    return it == dev_.end() ? nullptr : &it->second;
}

bool XingModel::open_and_check(const std::string& path, std::string& err) {
    if (!open_pack(path, pack_, err)) return false;
    path_ = path;
    int dev0 = 0;
    if (cudaGetDevice(&dev0) != cudaSuccess) dev0 = 0;
    card_dev_[0] = dev0;
    card_dev_[1] = dev0;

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

    if (!check_expert_layouts(err)) return false;

    read_fd_ = platform::open_fd_utf8(path);
    if (read_fd_ < 0) {
        err = "cannot open " + path;
        return false;
    }
    return true;
}

model::SplitSpec XingModel::split_spec(const model::GpuCards& c) const {
    const Geometry& g = pack_.geo;
    const uint64_t ctx = (uint64_t) std::max<int64_t>(req_.max_context, 1);
    const CacheLayout cl = CacheLayout::from_geo(g, kv_fp8_);

    model::SplitSpec s;
    for (int l = 0; l < g.n_layers; ++l) {
        uint64_t bytes = cl.kv_layer_bytes(ctx) + (g.is_full_indexer(l) ? cl.idx_layer_bytes(ctx) : 0);
        for (const auto& [name, t] : pack_.tensors) {
            if (model::pack_json::tensor_layer(name) == l) bytes += t.bytes;
        }
        s.layer.push_back(bytes);
    }

    uint64_t head_side = (uint64_t) g.n_vocab * sizeof(float);
    for (const auto& [name, t] : pack_.tensors) {
        if (name == "token_embd.weight") continue;
        if (model::pack_json::tensor_layer(name) < 0) head_side += t.bytes;
    }
    const uint64_t fp = xing41_forward_footprint_bytes(g, pack_);
    const uint64_t short_win = xing41_window_bytes(pack_, ctx, (int) std::min<uint64_t>(kShortPrefillChunk, ctx));
    const uint64_t fixed_card = fp + short_win + kWindowMargin + kModuleRoom;
    s.fixed = {fixed_card, fixed_card + head_side};

    split_room_.clear();
    uint64_t room_total = 0;
    const uint64_t vres_bytes = (uint64_t) std::max(req_.vram_reserve_mib, kScratchReserveMib) << 20;
    for (const model::GpuCards::Card& card : c.cards) {
        const core::OnDevice here(card.device);
        size_t free_b = 0, total_b = 0;
        const uint64_t raw = core::gpu_mem_info(&free_b, &total_b) == cudaSuccess ? (uint64_t) free_b : 0;
        const uint64_t r = raw > vres_bytes ? raw - vres_bytes : 0;
        split_room_.push_back(r);
        room_total += r;
    }
    s.room = split_room_;
    split_spec_ = s;

    // Weight routed-expert layers by leftover expert VRAM for automatic cuts so both symmetric and asymmetric
    // GPU pairs get balanced expert VRAM per layer.
    uint64_t base_total = s.fixed[0] + s.fixed[1];
    double wsum = 0.0;
    for (int l = 0; l < g.n_layers; ++l) {
        base_total += s.layer[(size_t) l];
        if (has_experts(l)) wsum += (double) pack_.experts[(size_t) l].blob_bytes;
    }
    if (c.diag_cut <= 0 && c.cards.size() == 2 && c.cards[0].device != c.cards[1].device &&
        wsum > 0.0 && room_total > base_total) {
        const double expert_budget = (double) ((room_total - base_total) * 3 / 4);
        for (int l = 0; l < g.n_layers; ++l) {
            if (!has_experts(l)) continue;
            const uint64_t full_e = pack_.experts[(size_t) l].blob_bytes * (uint64_t) g.n_expert;
            const uint64_t want_e = (uint64_t) (expert_budget * ((double) pack_.experts[(size_t) l].blob_bytes / wsum));
            s.layer[(size_t) l] += std::min(want_e, full_e);
        }
    }
    return s;
}

bool XingModel::split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string& err) {
    const Geometry& g = pack_.geo;
    int cut_l = cut.first[1];
    if (g.n_layers > g.n_dense + 1 && cut_l <= g.n_dense) {
        cut_l = g.n_dense + 1;
        basalt::log::info("basalt xing41", "layer split: moved cut to layer %d so card 0 holds an expert layer", cut_l);
    }
    if (cut_l <= 0 || cut_l >= g.n_layers) {
        err = "gpu-mode split: invalid cut at layer " + std::to_string(cut_l) + " of " + std::to_string(g.n_layers);
        return false;
    }
    if (cut_l != cut.first[1] && !split_spec_.layer.empty()) {
        uint64_t need[2] = {split_spec_.fixed[0], split_spec_.fixed[1]};
        for (int l = 0; l < g.n_layers; ++l) need[l >= cut_l] += split_spec_.layer[(size_t) l];
        for (int c = 0; c < 2; ++c) {
            if (c < (int) split_room_.size() && need[c] > split_room_[(size_t) c]) {
                err = "gpu-mode split: at layer " + std::to_string(cut_l) + ", card " + std::to_string(c) +
                      " needs " + model::gib(need[c]) + " and has only " + model::gib(split_room_[(size_t) c]);
                return false;
            }
        }
        split_need_.assign(std::begin(need), std::end(need));
    } else {
        split_need_ = cut.need;
    }

    cut_ = cut_l;
    card_dev_[0] = devices[0];
    card_dev_[1] = devices[1];
    if (card_dev_[0] != card_dev_[1]) {
        core::enable_peer_access_pair(card_dev_[0], card_dev_[1]);
        core::enable_peer_access_pair(card_dev_[1], card_dev_[0]);
    }
    basalt::log::info("basalt xing41", "layer split: layers 0..%d on CUDA%d, %d..%d with head on CUDA%d%s",
                      cut_ - 1, card_dev_[0], cut_, g.n_layers - 1, card_dev_[1],
                      g.is_full_indexer(cut_) ? "" : " (IndexShare handoff)");
    return true;
}

std::string XingModel::split_part(size_t card) const {
    if (card >= split_need_.size()) return {};
    return "with experts and caches (" + model::gib(split_need_[card]) + ")" + (card == 0 ? "" : ", head");
}

bool XingModel::load_dense_weights(core::LoadPlan& reads, std::string& err) {
    const Geometry& g = pack_.geo;
    uint64_t total[2] = {0, 0};
    const int dense_file = reads.file_fd(read_fd_);
    for (const auto& [name, t] : pack_.tensors) {
        if (name == "token_embd.weight") continue;   // read on demand from disk
        const int tl = model::pack_json::tensor_layer(name);
        const int card = tl >= 0 ? card_of(tl) : head_card();
        const int dev = card_device(card);
        const core::OnDevice here(dev);

        DevTensor d;
        d.name = name;
        d.device = dev;
        d.type = t.type;
        d.bytes = t.bytes;
        d.shape = t.shape;
        if (cudaMalloc(&d.ptr, (size_t) d.bytes) != cudaSuccess) {
            err = "out of device memory loading " + name + " on CUDA" + std::to_string(dev);
            return false;
        }
        core::LoadItem it;
        it.file = dense_file;
        it.off = t.offset;
        it.bytes = t.bytes;
        it.dev = d.ptr;
        it.device = dev;
        it.conv = core::Conv::Copy;
        reads.add(it);
        total[card] += d.bytes;
        dev_.emplace(name, std::move(d));
    }

    // Upload the 32-float YaRN inverse-frequency table onto every active card.
    const RopeTable rt = make_yarn_rope_table(g.qk_rope, g.rope_theta, g.yarn_factor, g.yarn_orig_ctx,
                                              g.yarn_beta_fast, g.yarn_beta_slow);
    for (int c = 0; c < cards(); ++c) {
        const core::OnDevice here(card_device(c));
        if (cudaMalloc(reinterpret_cast<void**>(&d_rope_step_[c]), sizeof(rt.step)) != cudaSuccess ||
            cudaMemcpy(d_rope_step_[c], rt.step, sizeof(rt.step), cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "failed to upload YaRN rope table on CUDA" + std::to_string(card_device(c));
            return false;
        }
    }

    int n_moe_layers = 0;
    for (const ExpertLayer& e : pack_.experts) {
        if (e.blob_bytes != 0) ++n_moe_layers;
    }
    if (split()) {
        basalt::log::info("basalt xing41",
                          "%zu dense tensors (%.2f MiB on CUDA%d, %.2f MiB on CUDA%d), %d MoE layers, %d/%d full indexers",
                          dev_.size(), (double) total[0] / 1048576.0, card_dev_[0], (double) total[1] / 1048576.0,
                          card_dev_[1], n_moe_layers, g.num_full_indexers(), g.n_layers);
    } else {
        basalt::log::info("basalt xing41", "%zu dense tensors (%.2f MiB on GPU), %d MoE layers, %d/%d full indexers",
                          dev_.size(), (double) total[0] / 1048576.0, n_moe_layers, g.num_full_indexers(), g.n_layers);
    }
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
        if (!has_experts(l)) continue;
        const ExpertLayer& e = pack_.experts[(size_t) l];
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

core::ExpertTierSpec XingModel::tier_spec(int card) const {
    const Geometry& g = pack_.geo;
    const int l_lo = layer_begin(card);
    const int l_hi = layer_end(card);
    core::ExpertTierSpec s;
    s.area = "basalt xing41";
    s.name = "xing41";
    s.n_expert = g.n_expert;
    s.top_k = g.n_used;
    s.n_embd = g.n_embd;
    s.n_ff = g.n_ff_exp;
    for (int l = l_lo; l < l_hi; ++l) {
        if (!has_experts(l)) continue;
        const ExpertLayer& e = pack_.experts[(size_t) l];
        s.layers.push_back({e.gu_type, e.d_type, e.offset, e.blob_bytes, 0.0f});
    }
    s.n_layers = (int) s.layers.size();
    s.path = path_;
    s.fd = read_fd_;
    s.range = pack_.experts_range;
    if (!split()) {
        s.gpus = req_.gpus;
    } else {
        s.gpus.mode = program::GpuMode::One;
        s.gpus.cards.push_back({});
        s.gpus.cards.back().device = card_device(card);
    }
    s.diag_tier_ram = req_.diag_tier_ram;
    s.diag_tier_vram = req_.diag_tier_vram;
    s.diag_tier_frozen = req_.diag_tier_frozen;
    s.route_tail_skip = req_.route.tail_skip;
    s.route_prior = req_.route.prior;
    s.vram_reserve_mib = req_.vram_reserve_mib;
    s.peer_reserve_mib = req_.peer_reserve_mib;
    s.peer_reserves_mib = req_.peer_reserves_mib;
    s.expert_cache = req_.expert_cache;
    if (split() && req_.resident_budget > 0) {
        uint64_t mine_b = 0, total_b = 0;
        for (int l = 0; l < g.n_layers && l < (int) pack_.experts.size(); ++l) {
            const uint64_t b = pack_.experts[(size_t) l].blob_bytes;
            total_b += b;
            if (l >= l_lo && l < l_hi) mine_b += b;
        }
        s.resident_budget = total_b > 0 ? (uint64_t) ((double) req_.resident_budget * ((double) mine_b / (double) total_b))
                                        : req_.resident_budget;
    } else {
        s.resident_budget = req_.resident_budget;
    }
    if (!split()) {
        s.pool_workers = req_.pool_workers;
    } else {
        const kernels::cpu::PoolAffinity aff =
            req_.pool_affinity_given ? req_.pool_affinity : kernels::cpu::PoolAffinity::All;
        if (!split_pool_) {
            split_pool_ = std::make_shared<kernels::cpu::ExpertPool>(
                kernels::cpu::start_pool_workers(req_.pool_workers, req_.pool_affinity_given, aff), aff);
        }
        s.shared_pool = split_pool_;
    }
    s.pool_affinity = req_.pool_affinity;
    s.pool_affinity_given = req_.pool_affinity_given;
    s.expert_profile = req_.expert_profile;
    s.learn_profile = !req_.expert_profile_save.empty();
    if (split()) {
        int total_moe = 0, moe_before = 0;
        for (int l = 0; l < g.n_layers; ++l) {
            if (!has_experts(l)) continue;
            if (l < l_lo) ++moe_before;
            ++total_moe;
        }
        s.profile_layers = total_moe;
        s.profile_layer_lo = moe_before;
    }
    s.lend_segment = kExpertLendSegment;
    s.fetch_scratch = kFetchScratchBlobs;
    s.fetch_spill_hits = (!split() && req_.gpus.cards.size() <= 1);
    s.admit_uses = kAdmitUses;
    s.claims_per_row = kClaimsPerRow;
    s.victim_half_life = kVictimHalfLife;
    s.admit_margin = kAdmitMargin;
    if (!split() && prompt_moe_usable(pack_)) {
        s.share_stride = prompt_stage_stride(pack_);
        s.share_max_tokens = kMaxPrefillChunk;
    }
    return s;
}

bool XingModel::ensure_tiers(core::LoadPlan& reads, std::string& err) {
    const Geometry& g = pack_.geo;
    const int own_mib = (int) (footprint_[0] / (1ull << 20));
    const program::VramReserve reserve =
        program::resolve_vram_reserve(req_.vram_reserve_given, req_.vram_reserve_mib, 0, kScratchReserveMib + own_mib);
    program::log_vram_reserve("basalt xing41", reserve);
    req_.vram_reserve_mib = reserve.mib;

    const int64_t ctx = req_.max_context > 0 ? req_.max_context : std::max<int64_t>(g.context_length, 1024);
    const int win_full = (int) std::min<int64_t>(kMaxPrefillChunk, std::max<int64_t>(ctx, 1));
    const int win_short = (int) std::min<int64_t>(kShortPrefillChunk, std::max<int64_t>(ctx, 1));

    tier_idx_.assign((size_t) g.n_layers, -1);
    total_moe_layers_ = 0;
    for (int l = 0; l < g.n_layers; ++l) {
        if (has_experts(l)) ++total_moe_layers_;
    }
    for (int c = 0; c < cards(); ++c) {
        int next = 0;
        for (int l = layer_begin(c); l < layer_end(c); ++l) {
            if (has_experts(l)) tier_idx_[(size_t) l] = next++;
        }
        if (tier_[c] || next == 0) continue;

        const core::OnDevice here(card_device(c));
        constexpr unsigned kPinned = cudaHostAllocMapped | cudaHostAllocPortable;
        const size_t rows_bytes = (size_t) kExpertRows * (size_t) g.n_used * (size_t) g.n_embd * sizeof(float);
        const size_t act_bytes = (size_t) kExpertRows * (size_t) g.n_embd * sizeof(float);
        if (cudaHostAlloc(reinterpret_cast<void**>(&h_rows_[c]), rows_bytes, kPinned) != cudaSuccess ||
            cudaHostAlloc(reinterpret_cast<void**>(&h_act_[c]), act_bytes, kPinned) != cudaSuccess) {
            err = "cannot allocate pinned expert rows";
            return false;
        }
        if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&h_rows_dev_[c]), h_rows_[c], 0) != cudaSuccess) {
            err = "cannot map pinned expert rows for device";
            return false;
        }

        tier_[c] = std::make_shared<core::ExpertTier>(tier_spec(c));
        core::ExpertTier::Reserve r;
        r.copies = cache_bytes_[c] + kModuleRoom;
        r.homes = cache_bytes_[c] + xing41_window_bytes(pack_, (uint64_t) ctx, win_full) + kWindowMargin + kModuleRoom;
        r.beside_homes = xing41_window_bytes(pack_, (uint64_t) ctx, win_short) + kWindowMargin + kFetchScratchReserve;
        r.modules = kModuleRoom;
        if (!tier_[c]->open(r, h_rows_[c], reads, err)) {
            tier_[c].reset();
            return false;
        }
    }
    return true;
}

model::Result XingModel::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                              std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (req.paths.empty()) return {model::Status::Error, "xing41: no model path"};
    std::string err;
    if (!open_and_check(req.paths.front(), err)) return {model::Status::Error, "xing41: " + err};

    const Geometry& g = geo();
    kv_fp8_ = (req.kv != "fp16");
    int64_t context = req.max_context > 0 ? req.max_context : g.context_length;
    if (context <= 0) context = 1024;
    if (g.context_length > 0 && context > g.context_length) context = g.context_length;

    req_ = req;
    req_.sessions = 1;
    req_.max_context = context;

    if (req.gpus.mode == program::GpuMode::Split && req.gpus.cards.size() >= 2) {
        if (req.expert_cache > 0) {
            return {model::Status::Error,
                    "xing41: gpu-mode split does not support --expert-cache (both cards would cap their tiers)"};
        }
        if (!split_open(req.gpus, err)) return {model::Status::Error, "xing41: " + err};
    }

    if (!load_dense_weights(reads, err)) return {model::Status::Error, "xing41: " + err};

    const CacheLayout cl = CacheLayout::from_geo(g, kv_fp8_);
    for (int c = 0; c < cards(); ++c) {
        cache_bytes_[c] = cl.range_bytes(g, layer_begin(c), layer_end(c), (uint64_t) context);
        footprint_[c] = xing41_forward_footprint_bytes(g, pack_);
    }

    if (!ensure_tiers(reads, err)) return {model::Status::Error, "xing41: " + err};

    std::unique_ptr<model::ModelSession> s = make_session_impl(*this, (uint64_t) context, kv_fp8_, err);
    if (!s) return {model::Status::Error, err};
    sessions.push_back(std::move(s));
    return {};
}

model::Result XingModel::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>&) {
    std::string err;
    for (int c = 0; c < cards(); ++c) {
        if (!tier_[c]) continue;
        const core::OnDevice here(card_device(c));
        if (!tier_[c]->attach(err)) return {model::Status::Error, "xing41: " + err};
    }
    return {};
}

}  // namespace basalt::models::xing41
