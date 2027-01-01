// src/models/ernie55/model.cpp - loads an ERNIE-5.5-Flash .basalt pack: dense/attention/mHC weights to GPU 0,
// BF16 token embeddings to host RAM, output head BF16->Q8_0 on GPU 0, and MXFP4 routed experts via core::ExpertTier.
#include "models/ernie55/model.hpp"

#include "basalt/prefill/moe_stq.hpp"

#include "basalt/models/vram_reserve.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/log.hpp"
#include "basalt/model/pack_json.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "models/ernie55/stq_peer_prefill.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <iterator>
#include <numeric>
#include <string_view>

namespace basalt::models::ernie55 {
namespace {

constexpr uint64_t kGiB = 1ull << 30;
constexpr int kTypeQ8_0 = 8;
constexpr int kTypeBF16 = 30;
constexpr int kTypeF32 = 0;
constexpr std::string_view kRouterSuffix = "ffn_gate_inp.weight";
constexpr int kAdmitUses = 2;
constexpr int kClaimsPerRow = 128;
constexpr int kVictimHalfLife = 256;
constexpr int kAdmitMargin = 2;

// The 42 MoE slots' decode routing demand measured on the deployed build (this wave's `split` + `1gpu` miss profiles):
// the mean absolute gap to the target acceptance rate per layer, damped 0.5 + 0.5 * ratio and mean-normalized to 1.000.
// The hot early layers and the hot last layer (L42) earn more of the main card's expert VRAM than a linear ramp gives.
constexpr float kLayerSlotWeights[42] = {
    1.282f, 1.164f, 1.174f, 1.096f, 1.296f, 1.169f, 1.105f,
    1.098f, 1.078f, 0.953f, 1.201f, 0.980f, 0.942f, 0.807f,
    0.918f, 0.968f, 1.222f, 0.972f, 1.016f, 0.885f, 0.990f,
    0.930f, 1.121f, 0.999f, 1.104f, 0.971f, 1.064f, 0.892f,
    1.095f, 0.888f, 0.880f, 0.815f, 0.845f, 0.795f, 0.851f,
    0.749f, 0.909f, 0.754f, 0.934f, 0.780f, 0.985f, 1.321f,
};

// ---- gpu-mode split: the layer split's hooks (model/split_hooks.hpp)

// what a card holds for the forward's row buffers and state whatever its layers (the prompt path halves its chunk until
// the buffers fit, so this is the floor a run needs, not what it spends)
constexpr uint64_t kSplitPromptFloor = 1ull << 30;
// the HCA window ring's capacity (session_internal.hpp's kHcaWinCap)
constexpr int kSplitHcaWinCap = 256;

}  // namespace

uint64_t tensor_dev_bytes(const std::string& name, const TensorRef& t) {
    if (name == "output.weight" && t.type == kTypeBF16 && t.shape.size() == 2 && t.shape[0] % 32 == 0)
        return t.shape[0] * t.shape[1] / 32 * 34;
    const bool router_bf16 = t.type == kTypeF32 && name.size() > kRouterSuffix.size() &&
                             name.compare(name.size() - kRouterSuffix.size(), kRouterSuffix.size(), kRouterSuffix) == 0;
    return router_bf16 ? t.bytes / 2 : t.bytes;
}

ErnieModel::ErnieModel() = default;

ErnieModel::~ErnieModel() {
    for (auto& [name, t] : dev_) {
        if (!t.ptr) continue;
        core::OnDevice here(t.device);   // the tensor was placed on the card of its layer
        cudaFree(t.ptr);
    }
    for (size_t c = 0; c < shared_tier_.size(); ++c) {
        core::OnDevice here(card_device((int) c));   // a card's tier backs its slots on its own device
        shared_tier_[c].tier.reset();
        if (shared_tier_[c].h_x) cudaFreeHost(shared_tier_[c].h_x);
        if (shared_tier_[c].h_rows) cudaFreeHost(shared_tier_[c].h_rows);
    }
    if (fd_ >= 0) platform::close_fd(fd_);
}

const DevTensor* ErnieModel::tensor(const std::string& name) const {
    auto it = dev_.find(name);
    return it == dev_.end() ? nullptr : &it->second;
}

bool ErnieModel::embedding_row(int32_t token, float* out) const {
    const int64_t n = geo().n_embd;
    if (token < 0 || (int64_t) token >= geo().n_vocab) return false;
    const uint16_t* row = embd_ + (size_t) token * (size_t) n;
    for (int64_t i = 0; i < n; ++i) out[i] = kernels::f32_from_bf16(row[i]);
    return true;
}

size_t ErnieModel::expert_stride() const {
    size_t blob = 0, unit = 16;
    for (const ExpertLayer& el : pack_.experts) {
        blob = std::max<size_t>(blob, el.blob_bytes);
        if (!el.present) continue;
        std::vector<int> types{el.gu_type, el.d_type};
        for (size_t i = 0; i < el.expert_gu_type.size(); ++i) {
            types.push_back(el.expert_gu_type[i]);
            types.push_back(el.expert_d_type[i]);
        }
        for (int t : types) {
            if (kernels::cpu::exl3_supported(t) || kernels::cpu::stq_pair_supported(t)) continue;
            const size_t ts = ggml_type_size((ggml_type) t);
            if (ts > 0) unit = std::lcm(unit, ts);
        }
    }
    return (blob + unit - 1) / unit * unit;
}

bool ErnieModel::has_stq_layers() const {
    for (const ExpertLayer& el : pack_.experts) {
        if (!el.present) continue;
        if (kernels::cpu::exl3_supported(el.gu_type) || kernels::cpu::stq_pair_supported(el.gu_type) ||
            kernels::cpu::exl3_supported(el.d_type) || kernels::cpu::stq_pair_supported(el.d_type))
            return true;
    }
    return false;
}

bool ErnieModel::all_stq_layers() const {
    bool any = false;
    for (const ExpertLayer& el : pack_.experts) {
        if (!el.present) continue;
        any = true;
        if (!kernels::cpu::exl3_supported(el.gu_type) && !kernels::cpu::stq_pair_supported(el.gu_type)) return false;
    }
    return any;
}

bool ErnieModel::has_stq_pair1() const {
    if (!has_stq_layers()) return false;
    const Geometry& g = pack_.geo;
    if ((g.n_latent % 128) != 0 || (g.n_ff_exp % 128) != 0) return false;
    for (const ExpertLayer& el : pack_.experts) {
        if (!el.present) continue;
        if (el.has_per_expert()) {
            for (int i = 0; i < g.n_expert; ++i)
                if (kernels::cpu::stq_pair_supported(el.gu_type_of(i)) &&
                    kernels::cpu::stq_pair_supported(el.d_type_of(i)))
                    return true;
        } else if (kernels::cpu::stq_pair_supported(el.gu_type) && kernels::cpu::stq_pair_supported(el.d_type)) {
            return true;
        }
    }
    return false;
}

bool ErnieModel::all_stq_pair1() const {
    if (!has_stq_layers()) return false;
    const Geometry& g = pack_.geo;
    if ((g.n_latent % 128) != 0 || (g.n_ff_exp % 128) != 0) return false;
    bool any = false;
    for (const ExpertLayer& el : pack_.experts) {
        if (!el.present) continue;
        const bool is_stq = kernels::cpu::exl3_supported(el.gu_type) || kernels::cpu::stq_pair_supported(el.gu_type) ||
                            kernels::cpu::exl3_supported(el.d_type) || kernels::cpu::stq_pair_supported(el.d_type);
        if (!is_stq) continue;
        any = true;
        if (el.has_per_expert()) {
            for (int i = 0; i < g.n_expert; ++i)
                if (!kernels::cpu::stq_pair_supported(el.gu_type_of(i)) ||
                    !kernels::cpu::stq_pair_supported(el.d_type_of(i)))
                    return false;
        } else if (!kernels::cpu::stq_pair_supported(el.gu_type) || !kernels::cpu::stq_pair_supported(el.d_type)) {
            return false;
        }
    }
    return any;
}

core::ExpertTierSpec ErnieModel::tier_spec(int card) const {
    const Geometry& g = pack_.geo;
    const int lo = tier_lo(card), n = tier_n(card);
    core::ExpertTierSpec s;
    s.area = "basalt ernie55";
    s.name = "ernie55";
    s.n_layers = n;
    s.n_expert = g.n_expert;
    s.top_k = g.n_used;
    s.n_embd = g.n_latent;
    s.n_ff = g.n_ff_exp;
    for (int l = lo; l < lo + n; ++l) {
        const ExpertLayer& e = pack_.experts[(size_t) l];
        core::ExpertTierSpec::Layer lay;
        lay.gu_type = e.gu_type;
        lay.d_type = e.d_type;
        lay.offset = e.offset;
        lay.blob_bytes = e.blob_bytes;
        lay.clamp = 0.0f;
        lay.gate_softcap = g.gate_softcap;
        lay.up_softcap = g.up_softcap;
        if (e.has_per_expert()) {
            lay.expert_gu_type = e.expert_gu_type;
            lay.expert_up_type = e.expert_gu_type;
            lay.expert_d_type = e.expert_d_type;
            lay.expert_offset = e.expert_off;
            lay.expert_bytes = e.expert_bytes;
        }
        s.layers.push_back(std::move(lay));
    }
    s.path = path_;
    s.fd = fd_;
    s.range = pack_.experts_range;
    s.spill_paths = flags_.expert_spill_paths;
    if (const auto* sec = pack_.file.find("experts")) std::copy_n(sec->sha256, 32, s.experts_sha256.begin());
    if (cards() == 1) {
        s.gpus = gpus_;
    } else {   // the card of a split runs its own tier alone: no peers, its homes on its own device
        s.gpus.mode = program::GpuMode::One;
        s.gpus.cards.clear();
        s.gpus.cards.push_back({});
        s.gpus.cards.back().device = card_device(card);
    }
    s.diag_tier_ram = flags_.diag_tier_ram;
    s.diag_tier_vram = flags_.diag_tier_vram;
    s.diag_tier_frozen = flags_.diag_tier_frozen;
    s.route_tail_skip = flags_.route.tail_skip;
    s.route_prior = flags_.route.prior;
    s.vram_reserve_mib = flags_.vram_reserve_mib;
    s.peer_reserve_mib = flags_.peer_reserve_mib;
    s.peer_reserves_mib = flags_.peer_reserves_mib;
    s.expert_cache = flags_.expert_cache;
    s.resident_budget = flags_.resident_budget;
    if (cards() == 1) {
        s.pool_workers = flags_.pool_workers;
    } else {   // one CPU worker budget for the split: the machine's full count in ONE pool both tiers join
        const kernels::cpu::PoolAffinity aff =
            flags_.pool_affinity_given ? flags_.pool_affinity : kernels::cpu::PoolAffinity::All;
        if (!split_pool_)   // the tier specs come in card order; the first one's pool is the shared one
            split_pool_ = std::make_shared<kernels::cpu::ExpertPool>(
                kernels::cpu::start_pool_workers(flags_.pool_workers, flags_.pool_affinity_given, aff), aff);
        s.shared_pool = split_pool_;
    }
    s.pool_affinity = flags_.pool_affinity;
    s.pool_affinity_given = flags_.pool_affinity_given;
    s.expert_profile = flags_.expert_profile;
    if (cards() > 1) {   // the profile ranks every MoE layer; a split card's tier holds a slice and takes its slice of it
        s.profile_layers = g.n_layers - g.n_dense;
        s.profile_layer_lo = lo - g.n_dense;
    }
    s.admit_uses = kAdmitUses;
    s.claims_per_row = kClaimsPerRow;
    s.victim_half_life = kVictimHalfLife;
    s.admit_margin = kAdmitMargin;
    if (n == 42 && s.n_expert == 512)   // the measured per-layer demand spreads the card's expert VRAM (kLayerSlotWeights)
        s.layer_weights.assign(std::begin(kLayerSlotWeights), std::end(kLayerSlotWeights));
    else if (s.n_expert == 512 && g.n_layers - g.n_dense == 42 && n > 0 && n < 42)   // a split card: its slice of the weights
        s.layer_weights.assign(kLayerSlotWeights + (lo - g.n_dense), kLayerSlotWeights + (lo - g.n_dense) + n);
    s.share_max_tokens = 32768;
    s.share_stride = expert_stride();
    if (has_stq_layers() && s.share_max_tokens > 0) {
        uint64_t max_stq_blob = 0;
        for (const auto& tl : s.layers) {
            const bool layer_stq =
                kernels::cpu::exl3_supported(tl.gu_type) || kernels::cpu::stq_pair_supported(tl.gu_type) ||
                kernels::cpu::exl3_supported(tl.d_type) || kernels::cpu::stq_pair_supported(tl.d_type);
            if (!layer_stq) continue;
            max_stq_blob = std::max(max_stq_blob, tl.blob_bytes);
            for (uint64_t b : tl.expert_bytes) max_stq_blob = std::max(max_stq_blob, b);
        }
        StqPeerPrefill::Dims sp;
        sp.n_embd = g.n_latent;
        sp.n_ff = g.n_ff_exp;
        sp.max_tokens = s.share_max_tokens;
        sp.max_rows = (int64_t) s.share_max_tokens * g.n_used;
        sp.max_blob_bytes = max_stq_blob;
        sp.pair1_only = all_stq_pair1();
        s.peer_prefill_reserve_bytes = StqPeerPrefill::min_reserve_bytes(sp);
    }
    s.lend_segment = kExpertLendSegment;
    s.fetch_scratch = 24;   // non-evicting PCIe fetch scratch (24 x 6.38 MiB = 153 MiB/card): fetches cold RAM misses without thrashing LRU
    if (dspark_ && card == 0) {   // the drafter's host RAM counts once, on the card whose tier gives it the pool
        const uint64_t dh = dspark_->host_bytes();
        s.host.bytes = [dh]() { return dh; };
    }
    return s;
}

// ---- gpu-mode split: the layer split (model/split_hooks.hpp)

model::SplitSpec ErnieModel::split_spec(const model::GpuCards& c) const {
    const Geometry& g = pack_.geo;
    const int64_t want = req_->max_context > 0 ? req_->max_context : kDefaultContext;
    const uint64_t sessions = (uint64_t) std::max(req_->sessions, 1);   // every session runs its own caches
    // the MLA-DSA caches' positions at start, every session's: their bases, or the --kv-pool floor when more
    const int64_t dsa_held = ctxp::startup_positions(want, (int) sessions, req_->kv_floor);
    const bool fp8 = cache_fp8();
    const uint64_t hca_row = layout::hca_row_bytes(fp8, g.hca_head_dim);
    const uint64_t dsa_row = layout::dsa_row_bytes(fp8, g.mla_kv_lora, g.mla_qk_rope);
    const uint64_t idx_row = layout::idx_row_bytes(fp8, g.idx_dim);
    const int win_cap = std::max(g.window, kSplitHcaWinCap);
    const int hca_ratio = g.compress_ratios.empty() ? 128 : std::max(1, g.compress_ratios.front());
    model::SplitSpec s;
    for (int l = 0; l < g.n_layers; ++l) {
        uint64_t bytes = 0;
        for (const auto& [name, t] : pack_.tensors)
            if (model::pack_json::tensor_layer(name) == l) bytes += tensor_dev_bytes(name, t);
        uint64_t cache_bytes = 0;
        if (g.is_dsa(l))   // elastic MLA-DSA caches: dsa_held positions at start; more come from the expert tier on demand
            cache_bytes = (uint64_t) dsa_held * (dsa_row + idx_row);
        else   // every session's HCA window ring, its compressed rows and the compressor's partial-group state
            cache_bytes = ((uint64_t) win_cap * hca_row + ((uint64_t) want / hca_ratio + 2) * hca_row +
                           2ull * (uint64_t) hca_ratio * (uint64_t) g.hca_head_dim * 4) * sessions;
        s.layer.push_back(bytes + cache_bytes);
    }
    // what each card holds whatever its layers: the head side's global tensors and the drafter on card 1, the prompt
    // buffers' floor on both
    uint64_t head_side = 0;
    for (const auto& [name, t] : pack_.tensors)
        if (model::pack_json::tensor_layer(name) < 0 && name != "token_embd.weight")   // the embeddings ride in host RAM
            head_side += tensor_dev_bytes(name, t);
    if (req_ && req_->spec >= 2 && pack_.dspark.present)   // the drafter rides with the head: count it before plan_load
                                                          // (plan_load's own gate: --spec-oracle keeps draft off and loads it)
        head_side += ErnieDsparkDrafter::device_weight_bytes(pack_, std::max(0, req_->draft_experts));   // auto: as if none
    s.fixed = {kSplitPromptFloor, kSplitPromptFloor + head_side};
    if (has_stq_layers()) {
        const uint64_t stq_room = all_stq_pair1()
            ? (uint64_t) basalt::prefill::stq::scratch_bytes(1024, 32, g.n_latent, g.n_ff_exp) + (32ull << 20)
            : (6ull * (uint64_t) g.n_latent * (uint64_t) g.n_ff_exp * 2ull +
               2048ull * (uint64_t) g.n_latent * 4ull + (64ull << 20));
        for (uint64_t& f : s.fixed) f += stq_room;
    }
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
    split_spec_ = s;   // mandatory non-expert bytes: split_place validates moved cuts against these, not optional experts
    // Distribute both cards' leftover expert VRAM across MoE layers with a smooth early-layer weight (1.30 down to
    // 0.70, mean 1.0): early MoE layers route wider and need more LRU slots per layer to equalize miss rates across
    // both cards, while keeping the cut hardware-independent across any GPU VRAM pairing and context size.
    uint64_t base_total = s.fixed[0] + s.fixed[1];
    int n_moe = 0;
    for (int l = 0; l < g.n_layers; ++l) {
        base_total += s.layer[(size_t) l];
        if (l >= g.n_dense && (size_t) l < pack_.experts.size() && pack_.experts[(size_t) l].present &&
            pack_.experts[(size_t) l].blob_bytes > 0)
            ++n_moe;
    }
    if (c.diag_cut <= 0 && c.cards.size() == 2 && c.cards[0].device != c.cards[1].device && n_moe > 0 &&
        room_total > base_total) {
        const uint64_t expert_pool = (room_total - base_total) * 3 / 4;
        const double denom = n_moe > 1 ? (double) (n_moe - 1) : 1.0;
        int moe_i = 0;
        for (int l = 0; l < g.n_layers && (size_t) l < pack_.experts.size(); ++l) {
            if (l < g.n_dense || !pack_.experts[(size_t) l].present) continue;
            const uint64_t full_e = pack_.experts[(size_t) l].total_bytes(g.n_expert);
            if (full_e > 0) {
                const double w = n_moe > 1 ? (1.30 - 0.60 * ((double) moe_i / denom)) : 1.0;
                const uint64_t share = (uint64_t) ((double) expert_pool * (w / (double) n_moe));
                s.layer[(size_t) l] += std::min(share, full_e);
                ++moe_i;
            }
        }
    }
    return s;
}

bool ErnieModel::split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string& err) {
    const Geometry& g = pack_.geo;
    int cut_l = cut.first[1];
    if (cut_l <= g.n_dense) {   // card 0 keeps a layer its tier can serve its experts from
        cut_l = g.n_dense + 1;
        basalt::log::info("basalt ernie55", "layer split: the cut moved to layer %d, so the first card holds an expert layer",
                          cut_l);
    }
    if (req_ && req_->spec >= 2 && pack_.dspark.present) {  // the drafter reads its target layers' caches and selections,
                                                            // which stand on its own card with it (plan_load's own gate)
        int lo = g.n_layers;
        for (int l : pack_.dspark.target_layers) lo = std::min(lo, l);
        if (lo < cut_l) {
            err = "gpu-mode split: the drafter reads target layer " + std::to_string(lo) + ", which its card does not run; "
                  "give the second part a --diag-gpu-cut at or below layer " + std::to_string(lo) + " (or --spec 0)";
            return false;
        }
    }
    if (cut_l >= g.n_layers) {   // a card that runs no layer is not a split (and its tier would divide by a zero count)
        err = "gpu-mode split: the cut leaves the second card no layer (layer " + std::to_string(cut_l) + " of " +
              std::to_string(g.n_layers) + ")";
        return false;
    }
    if (cut_l != cut.first[1] && !split_spec_.layer.empty()) {   // the driver approved the cut before the moves: re-count
        uint64_t need[2] = {split_spec_.fixed.empty() ? 0 : split_spec_.fixed[0],
                            split_spec_.fixed.size() < 2 ? 0 : split_spec_.fixed[1]};
        for (int l = 0; l < g.n_layers; ++l) need[l >= cut_l] += split_spec_.layer[(size_t) l];
        for (int c = 0; c < 2; ++c)
            if (c < (int) split_room_.size() && need[c] > split_room_[(size_t) c]) {
                err = "gpu-mode split: at the cut before layer " + std::to_string(cut_l) + ", card " + std::to_string(c) +
                      " holds " + model::gib(need[c]) + " and has only " + model::gib(split_room_[(size_t) c]);
                return false;
            }
        split_need_.assign(std::begin(need), std::end(need));   // the bytes as this cut counts them, not the driver's
    } else {
        split_need_ = cut.need;
    }
    cut_ = cut_l;
    second_ = devices.size() > 1 ? devices[1] : -1;
    basalt::log::info("basalt ernie55", "layer split: layers 0..%d on CUDA%d, %d..%d with the head on CUDA%d", cut_ - 1,
                      device_, cut_, g.n_layers - 1, second_);
    return true;
}

std::string ErnieModel::split_part(size_t card) const {
    if (card >= split_need_.size()) return {};
    return "with their experts and caches (" + model::gib(split_need_[card]) + ")" +
           (card == 0 ? "" : dspark_ ? ", head and drafter" : ", head");
}

std::string ErnieModel::gpu_report(int card) const {
    if (card < 0) return {};
    if (cut_ > 0) return split_report((size_t) card);
    auto* p = peer();
    return p ? p->peer_report((size_t) card) : std::string();
}

model::Result ErnieModel::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                               std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (req.paths.empty()) return {model::Status::Error, "ernie55: no model path"};
    std::string err;
    const std::string& path = req.paths.front();
    if (!open_pack(path, pack_, err)) return {model::Status::Error, "ernie55: " + err};
    cudaGetDevice(&device_);
    const Geometry& g = pack_.geo;

    desc_.arch = "ernie55";
    desc_.n_layers = g.n_layers;
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.n_expert_shared = g.n_shared;
    desc_.context_length = g.context_length;
    for (const ExpertLayer& e : pack_.experts) {
        desc_.expert_gate_up_type.push_back(e.gu_type);
        desc_.expert_down_type.push_back(e.d_type);
    }

    if (!ctxp::cache_format(req.kv, cache_fmt_)) {
        return {model::Status::Error, "ernie55: unsupported --kv '" + req.kv + "' (use fp8 or fp16)"};
    }

    fd_ = platform::open_fd_utf8(path);
    if (fd_ < 0) return {model::Status::Error, "ernie55: cannot open " + path};
    const int file = reads.file_fd(fd_);

    // gpu-mode split: the layer split's cut before any tensor is placed, so every allocation below knows its card
    req_ = &req;
    const bool split_ok = split_open(req.gpus, err);
    req_ = nullptr;   // the request is the caller's: only the hooks above read it, through this pointer
    if (!split_ok) return {model::Status::Error, "ernie55: " + err};

    uint64_t dense_bytes = 0;
    for (const auto& [name, t] : pack_.tensors) {
        if (name == "token_embd.weight") {
            if (t.type != kTypeBF16 || t.shape.size() != 2 || t.shape[0] != (uint64_t) g.n_embd) {
                return {model::Status::Error, "ernie55: token_embd.weight is not BF16 [n_embd][vocab]"};
            }
            // a view of the file, not a copy: a token reads one row, and the pages stay with the OS file cache
            // instead of taking RAM the expert tier sizes itself from
            platform::MapOptions mo;
            mo.offset = t.offset / kEmbdMapAlign * kEmbdMapAlign;
            mo.bytes = t.offset + t.bytes - mo.offset;
            mo.shared = true;
            std::optional<platform::MappedFile> mf = platform::MappedFile::open_ro(path, &err, mo);
            if (!mf) return {model::Status::Error, "ernie55: cannot map token_embd.weight: " + err};
            embd_map_ = std::move(*mf);
            embd_ = reinterpret_cast<const uint16_t*>(embd_map_.data() + (t.offset - mo.offset));
            continue;
        }

        DevTensor d;
        d.type = t.type;
        d.bytes = t.bytes;
        d.shape = t.shape;
        // Load BF16 output.weight as Q8_0 on GPU 0
        const bool head_q8 = name == "output.weight" && t.type == kTypeBF16 && t.shape.size() == 2 && t.shape[0] % 32 == 0;
        if (head_q8) {
            d.type = kTypeQ8_0;
            d.bytes = t.shape[0] * t.shape[1] / 32 * 34;
        }
        // Pack router weights as BF16 via Bf16High only after verifying every F32 element is an exact BF16 value.
        bool router_bf16 = false;
        if (t.type == kTypeF32 && name.size() > kRouterSuffix.size() &&
            name.compare(name.size() - kRouterSuffix.size(), kRouterSuffix.size(), kRouterSuffix) == 0) {
            if (!f32_range_is_bf16(fd_, t.offset, t.bytes, router_bf16, err)) {
                return {model::Status::Error, "ernie55: " + name + ": " + err};
            }
        }
        if (router_bf16) {
            d.type = kTypeBF16;
            d.bytes = t.bytes / 2;
        }
        // the card of a split runs the tensor's layer (the global tensors and the head ride with the head card)
        const int tl = model::pack_json::tensor_layer(name);
        d.device = card_device(tl >= 0 ? card_of(tl) : head_card());
        core::OnDevice here(d.device);
        const uint64_t past =
            !t.shape.empty() && prefill::mmq::supported(d.type) ? prefill::mmq::read_past_bytes(d.type, (int64_t) t.shape[0]) : 0;
        if (cudaMalloc(&d.ptr, d.bytes + past) != cudaSuccess) {
            return {model::Status::Error, "ernie55: out of device memory loading " + name};
        }
        if (past > 0 && cudaMemset((uint8_t*) d.ptr + d.bytes, 0, past) != cudaSuccess) {
            return {model::Status::Error, "ernie55: failed to zero read-past tail of " + name};
        }
        core::LoadItem it;
        it.file = file;
        it.off = t.offset;
        it.bytes = t.bytes;
        it.dev = d.ptr;
        it.device = d.device;
        if (head_q8) it.conv = core::Conv::Bf16ToQ8_0;
        if (router_bf16) it.conv = core::Conv::Bf16High;
        reads.add(it);
        dense_bytes += d.bytes;
        dev_.emplace(name, std::move(d));
    }

    // Load bundled DSpark drafter when present and requested (--spec >= 2); it rides with the head card (plan_load)
    if (pack_.dspark.present && req.spec >= 2) {
        int gpu_cache;
        if (req.draft_experts >= 0) {   // --draft-experts: the user's number, clamped
            gpu_cache = std::clamp(req.draft_experts, 0, 128);
        } else {   // auto: the hot-expert VRAM the head card still has once its sessions' caches and a dense/scratch
                   // reserve are counted (a 96 GB card caches 96 experts a stage, a 32 GB one 32, a 16 GB one none:
                   // there the main model's expert tier wants every byte)
            const int64_t est_ctx = req.max_context > 0 ? req.max_context : kDefaultContext;
            const uint64_t n_sess = (uint64_t) std::max(req.sessions, 1);
            const int64_t dsa_held = ctxp::startup_positions(est_ctx, (int) n_sess, req.kv_floor);
            const bool fp8 = cache_fp8();
            const uint64_t hca_row = layout::hca_row_bytes(fp8, g.hca_head_dim);
            const int win_cap = std::max(g.window, kSplitHcaWinCap);
            const int hca_ratio = g.compress_ratios.empty() ? 128 : std::max(1, (int) g.compress_ratios.front());
            uint64_t cache_bytes = 0;   // the head card's startup caches, every session's, priced as split_spec does
            for (int l = 0; l < g.n_layers; ++l) {
                if (cards() == 2 && !req.gpus.diag_same && card_of(l) != head_card()) continue;   // the card's own layers
                if (g.is_dsa(l))   // elastic MLA-DSA caches: dsa_held positions at start
                    cache_bytes += (uint64_t) dsa_held *
                                   (layout::dsa_row_bytes(fp8, g.mla_kv_lora, g.mla_qk_rope) +
                                    layout::idx_row_bytes(fp8, g.idx_dim));
                else   // the HCA window ring, its compressed rows and the compressor's partial-group state
                    cache_bytes += ((uint64_t) win_cap * hca_row +
                                    ((uint64_t) est_ctx / hca_ratio + 2) * hca_row +
                                    2ull * (uint64_t) hca_ratio * (uint64_t) g.hca_head_dim * 4) * n_sess;
            }
            const uint64_t reserve = cache_bytes + kGiB;   // + 1 GiB: the drafter's dense and scratch
            size_t free_b = 0, total_b = 0;
            {
                core::OnDevice here(card_device(head_card()));
                if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) free_b = 0;   // probe failed: no cache
            }
            const uint64_t avail = free_b > reserve ? (uint64_t) free_b - reserve : 0;
            gpu_cache = dspark_auto_cache(avail);
            basalt::log::info("basalt ernie55", "dspark: auto gpu-cache %d experts/stage (%.1f GiB free after caches)",
                              gpu_cache, (double) avail / (double) kGiB);
        }
        dspark_ = ErnieDsparkDrafter::plan_load(*this, file, reads, std::max(req.sessions, 1), gpu_cache, err);
        if (!dspark_) return {model::Status::Error, err};
        basalt::log::info("basalt ernie55",
                          "dspark drafter: %d stages, block=%d, gpu-cache=%d/stage, %.2f GiB GPU %d + %.2f GiB RAM, windows <= %d (--spec 0: off)",
                          dspark_->n_stages(), dspark_->block_size(), gpu_cache,
                          (double) dspark_->device_bytes() / (double) kGiB, card_device(head_card()),
                          (double) dspark_->host_bytes() / (double) kGiB,
                          std::min(req.spec, dspark_->block_size() + 1));
    }

    // Plan context against remaining VRAM; with a split, per card (only that card's HCA/DSA layers against that card's
    // free memory) and the run takes what both cards agree on (--diag-gpu-same puts both parts on one card, which
    // sizes as a single card does)
    {
        const int hca_ratio = g.compress_ratios.empty() ? 128 : std::max(1, g.compress_ratios.front());
        if (cards() == 2 && !req.gpus.diag_same) {
            const int64_t want = req.max_context > 0 ? req.max_context : kDefaultContext;
            const uint64_t n_sessions = (uint64_t) std::max(req.sessions, 1);
            int64_t least = 0;
            for (int c = 0; c < 2; ++c) {
                int hca = 0, dsa = 0;
                for (int l = 0; l < g.n_layers; ++l)
                    if (card_of(l) == c) (g.is_dsa(l) ? dsa : hca) += 1;
                size_t free_b = 0, total_b = 0;
                core::OnDevice here(card_device(c));
                basalt::core::gpu_mem_info(&free_b, &total_b);
                const ctxp::Plan p = ctxp::plan_context(
                    want, g.context_length, free_b / n_sessions, hca, dsa, hca_ratio,
                    g.hca_head_dim, g.mla_kv_lora, g.mla_qk_rope, g.idx_dim, cache_fmt_, (int) n_sessions);
                if (!p.error.empty())
                    return {model::Status::Error, "ernie55: card " + std::to_string(c) + ": " + p.error};
                least = least == 0 ? p.context : std::min(least, p.context);
            }
            ctx_ = least;
        } else {
            size_t free_b = 0, total_b = 0;
            basalt::core::gpu_mem_info(&free_b, &total_b);
            const int n_sessions = std::max(req.sessions, 1);
            const ctxp::Plan p = ctxp::plan_context(
                req.max_context > 0 ? req.max_context : kDefaultContext, g.context_length,
                free_b / (uint64_t) n_sessions, g.num_hca_layers(), g.num_dsa_layers(), hca_ratio,
                g.hca_head_dim, g.mla_kv_lora, g.mla_qk_rope, g.idx_dim, cache_fmt_, n_sessions);
            if (!p.error.empty()) return {model::Status::Error, "ernie55: " + p.error};
            ctx_ = p.context;
        }
    }

    basalt::log::info("basalt ernie55", "%zu dense tensors (%.2f GiB on GPU %d), ctx=%lld, kv=%s, %d HCA + %d MLA-DSA",
                      dev_.size(), (double) dense_bytes / (double) kGiB, device_, (long long) ctx_,
                      cache_fp8() ? "fp8" : "fp16", g.num_hca_layers(), g.num_dsa_layers());

    flags_ = req;
    {
        const program::VramReserve reserve = program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kErnie55Reserve.mib, 0);
        program::log_vram_reserve("basalt ernie55", reserve);
        flags_.vram_reserve_mib = reserve.mib;
    }
    path_ = path;
    gpus_ = req.gpus;
    planning_ = &reads;
    model::Result r;
    for (int i = 0; r.ok() && i < std::max(req.sessions, 1); ++i) {
        std::unique_ptr<model::ModelSession> s = make_session(*this, err);
        if (!s) r = {model::Status::Error, "ernie55: " + err};
        else sessions.push_back(std::move(s));
    }
    if (r.ok()) r = sessions.front()->prepare();
    planning_ = nullptr;
    return r;
}

model::Result ErnieModel::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>&) {
    std::string err;
    for (size_t c = 0; c < shared_tier_.size(); ++c) {   // a tier reserves and backs its slots on the card that runs its layers
        if (!shared_tier_[c].tier) continue;
        core::OnDevice here(card_device((int) c));
        if (!shared_tier_[c].tier->attach(err)) return {model::Status::Error, "ernie55: " + err};
    }
    return {};
}

model::PeerHooks* ErnieModel::peer() const { return cards() == 1 ? shared_tier_[0].tier.get() : nullptr; }

}  // namespace basalt::models::ernie55
