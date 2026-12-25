// src/models/mistral5/model_tier.cpp - the model's expert tiers: the descriptor each card's tier opens from (its
// own slice of the expert layers with a split, on a one-card GpuCards so no peer machinery opens) and the per-card
// open that fills tiers_ and pins the CPU pool rows beside every card's device.
#include "models/mistral5/model.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/session_internal.hpp"
#include "models/mistral5/split_plan.hpp"
#include "models/mistral5/split_run.hpp"
#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/mapped_table.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/core/tier_policy.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/prefill/mx8_dense.hpp"
#include "basalt/log.hpp"
#include "basalt/model/batch_rows.hpp"
#include "basalt/model/flag_defaults.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/spec/draft_vocab.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <iterator>

namespace basalt::models::mistral5 {

namespace {

constexpr uint64_t kMiB = 1ull << 20;
}  // namespace


// The tier descriptor of card `card`: with one card every routed layer of the pack, with a split only that card's slice
// of the expert layers (its block MoE layers in order, then the MTP layer on card 0) on a one-card GpuCards so the tier
// opens no peer machinery and joins the split's one shared CPU pool.
core::ExpertTierSpec Mistral5Model::tier_spec(int card) const {
    const Geometry& g = pack_.geo;
    core::ExpertTierSpec s;
    s.area = "basalt mistral5";
    s.name = "mistral5";
    s.n_expert = g.n_expert;
    s.top_k = g.n_used;
    s.n_embd = g.n_latent;
    s.n_ff = g.n_ff_exp;
    if (split()) {
        const TierLayerSlice slice = split_tier_slice(g, cut_first_, card, mtp_, (int) pack_.experts.size());
        s.n_layers = (int) slice.layers.size();
        for (int gi : slice.layers) {
            const ExpertLayer& el = pack_.experts[(size_t) gi];
            core::ExpertTierSpec::Layer lay;
            lay.gu_type = el.gu_type;
            lay.d_type = el.d_type;
            lay.offset = el.offset;
            lay.blob_bytes = el.blob_bytes;
            lay.relu2 = g.clamp;
            s.layers.push_back(lay);
        }
        s.layer_weights = slice.weights;
        s.gpus.mode = program::GpuMode::One;
        s.gpus.cards.clear();
        s.gpus.cards.push_back(model::GpuCards::Card{});
        s.gpus.cards.back().device = card_device(card);
        const int total_profile_layers = g.mtp_layers > 0 ? g.n_moe + 1 : g.n_moe;
        if (!slice.layers.empty() && total_profile_layers > 0 && (int) slice.layers.size() <= total_profile_layers) {
            s.profile_layers = total_profile_layers;
            s.profile_layer_lo = 0;
            s.profile_layer_ids = slice.layers;
        }
        const kernels::cpu::PoolAffinity aff =
            flags_.pool_affinity_given ? flags_.pool_affinity : kernels::cpu::PoolAffinity::All;
        if (!split_pool_)
            split_pool_ = std::make_shared<kernels::cpu::ExpertPool>(
                kernels::cpu::start_pool_workers(flags_.pool_workers, flags_.pool_affinity_given, aff), aff);
        s.shared_pool = split_pool_;
    } else {
        const int layers = (int) pack_.experts.size();
        s.n_layers = layers;
        for (const ExpertLayer& el : pack_.experts) {
            core::ExpertTierSpec::Layer lay;
            lay.gu_type = el.gu_type;
            lay.d_type = el.d_type;
            lay.offset = el.offset;
            lay.blob_bytes = el.blob_bytes;
            lay.relu2 = g.clamp;
            s.layers.push_back(lay);
        }
        s.gpus = flags_.gpus;
        if (layers == (int) std::size(kLayerSlotWeights) || layers == (int) std::size(kLayerSlotWeights) - 1)
            s.layer_weights.assign(std::begin(kLayerSlotWeights), std::begin(kLayerSlotWeights) + layers);
        if (g.mtp_layers > 0 && layers == g.n_moe) {
            s.profile_layers = g.n_moe + 1;
            s.profile_layer_lo = 0;
        }
        // The final layer is the drafter. Its weights keep the pack layout when sector packing is off.
        // Keep this assignment outside profile_layers: the drafter layer is what enables it.
        s.mxfp4_sector_layers = mxfp4_sector_layers_of(g, layers, mtp_, slots_, flags_);
    }
    s.path = flags_.paths.empty() ? std::string() : flags_.paths.front();
    s.fd = fd_;
    s.range = pack_.experts_range;
    s.diag_tier_ram = flags_.diag_tier_ram;
    s.diag_tier_vram = flags_.diag_tier_vram;
    s.diag_tier_frozen = flags_.diag_tier_frozen;
    s.keep_homes = flags_.mmap_experts;
    if (flags_.mmap_experts) {
        s.diag_tier_ram = 0;   // keep VRAM homes pinned, back all off-card experts directly from MappedFile (0 pinned RAM)
        basalt::log::info("basalt mistral5", "mmap-experts: VRAM homes pinned, off-card experts backed by mmap (0 pinned RAM)");
    }
    s.vram_reserve_mib = split() && card != 0 ? (int) (kSplitMargin >> 20) : reserve_mib_;   // the floor the tier's copies never grow into
    s.peer_reserve_mib = flags_.peer_reserve_mib;
    s.peer_reserves_mib = flags_.peer_reserves_mib;
    s.peer_split = !split() && flags_.gpus.cards.size() > 2;   // with several second cards, each holds a share of every layer
    // Prompt passes stage every off-card expert. Leave room on the peer to map the RAM sources.
    if (!split() && flags_.gpus.mode == program::GpuMode::Peer && flags_.gpus.cards.size() == 2 &&
        !flags_.peer_reserve_given && flags_.peer_reserves_mib.empty() &&
        flags_.peer_reserve_mib == model::flag_default::peer_reserve_mib && !flags_.resident_budget &&
        s.diag_tier_ram < 0) {
        uint64_t slot = 0;
        for (const ExpertLayer& el : pack_.experts) slot = std::max(slot, (el.blob_bytes + 255) / 256 * 256);
        const uint64_t unit = slot * (uint64_t) pack_.experts.size();
        const uint64_t bytes = unit * (g.n_expert + 1);   // one swap spare per layer
        s.peer_prefill_reserve_bytes =
            core::host_vmm_peer_reserve(flags_.gpus.cards[1].device, flags_.peer_reserve_mib * kMiB, bytes, unit);
        if (s.peer_prefill_reserve_bytes)
            basalt::log::info(s.area.c_str(), "peer headroom for prompt copies: %.1f MiB extra",
                              (double) s.peer_prefill_reserve_bytes / kMiB);
    }
    s.expert_cache = flags_.expert_cache;
    s.resident_budget = flags_.resident_budget;
    s.pool_workers = flags_.pool_workers;
    s.pool_affinity = flags_.pool_affinity;
    s.pool_affinity_given = flags_.pool_affinity_given;
    s.expert_profile = flags_.expert_profile;
    s.admit_uses = kAdmitUses;
    s.claims_per_row = kClaimsPerRow;
    s.victim_half_life = kVictimHalfLife;
    s.admit_margin = kAdmitMargin;
    s.lead_copies = true;
    s.lend_segment = 128ull << 20;   // a long prompt borrows part of the copies (PromptPath::begin)
    s.sparse_down = true;
    s.lead_quantizer = true;   // the decode experts' activations: bk::native_quantize_q8_1 (session_forward.cpp)
    return s;
}

// The tiers: copies of the experts on each card beside what its context needs (every expert in RAM where it holds them),
// which a long prompt and SLEEP give back.
bool Mistral5Model::open_tier(const model::LoadRequest& req, const Sizing& sizing, core::LoadPlan& reads, std::string& err) {
    return open_tier_cards(req, sizing, {}, reads, err);
}

bool Mistral5Model::open_tier(const model::LoadRequest& req, const std::vector<uint64_t>& need, core::LoadPlan& reads,
                              std::string& err) {
    return open_tier_cards(req, Sizing{}, need, reads, err);
}

bool Mistral5Model::open_tier_cards(const model::LoadRequest& req, const Sizing& sizing, const std::vector<uint64_t>& need,
                                    core::LoadPlan& reads, std::string& err) {
    const Geometry& g = pack_.geo;
    const uint64_t slot = expert_slot(pack_.experts);
    stage_slot_ = slot;
    const int ncards = split() ? cards() : 1;
    tiers_.clear();
    tiers_.resize((size_t) ncards);
    experts_.clear();
    experts_.resize((size_t) ncards);
    tier_rows_.assign((size_t) ncards, nullptr);
    prompt_reserve_card_.assign((size_t) ncards, 0);
    // With every part on card 0 (--diag-gpu-same), each tier keeps its own part's need and every later part's free:
    // a tier opened first must not take room the later parts' tiers and sessions still need.
    std::vector<uint64_t> reserved;
    if (split_same()) {
        reserved.assign((size_t) ncards, 0);
        const auto need_at = [&](int i) {
            return (size_t) i < need.size() ? need[(size_t) i] : (need.empty() ? 0 : need.front());
        };
        uint64_t tail = 0;
        for (int i = ncards - 1; i >= 0; --i) {
            tail += need_at(i);
            reserved[(size_t) i] = tail;
        }
    }
    for (int c = 0; c < ncards; ++c) {
        const core::OnDevice on(card_device(c));
        core::ExpertTierSpec s = tier_spec(c);
        float* rows = nullptr;
        if (cudaHostAlloc((void**) &rows, (size_t) window_rows() * g.n_used * g.n_latent * sizeof(float),
                          cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot pin the experts' host rows";
            return false;
        }
        tier_rows_[(size_t) c] = rows;
        if (!split() || req.gpus.mode == program::GpuMode::Peer)
            core::PeerExperts::set_capacity(window_rows() * g.n_used);   // a second card takes a whole window's pairs in one launch
        auto tier = std::make_unique<core::ExpertTier>(std::move(s));
        const uint64_t card_need =
            !reserved.empty()
                ? reserved[(size_t) c]
                : (split() ? ((size_t) c < need.size() ? need[(size_t) c] : (need.empty() ? 0 : need.front()))
                           : sizing.need);
        Sizing szc = sizing;
        szc.need = card_need;
        if (split()) {
            szc.slot = slot;
            szc.prompt_room = PromptPath::reserve_bytes(g, ctx_);
        }
        prompt_reserve_card_[(size_t) c] = szc.prompt_room;
        const core::ExpertTier::Reserve res = tier_reserve(szc);
        if (!tier->open(res, rows, reads, err)) return false;
        tiers_[(size_t) c] = std::move(tier);
    }
    stage_experts_ = g.n_expert;
    return true;
}

}  // namespace basalt::models::mistral5
