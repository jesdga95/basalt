// src/models/deepseek41/model_split_plan.cpp - DsModel's part of --gpu-mode split: what each card's stage holds and where the layers are cut.
#include "basalt/models/vram_reserve.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/tier_policy.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/model/pack_json.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/layer_ops.hpp"

#include "basalt/artifact/dequant.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/q6k_vhead.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "models/deepseek41/attn_batch.hpp"
#include "models/deepseek41/context_policy.hpp"
#include "models/deepseek41/dspark.hpp"
#include "models/deepseek41/dspark_kernels.hpp"
#include "models/deepseek41/prefill_ffn.hpp"
#include "models/deepseek41/session.hpp"
#include "models/deepseek41/stq_peer_prefill.hpp"
#include "models/deepseek41/vhead_policy.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace basalt::models::deepseek41 {

namespace {

// what a card holds for a forward's row buffers and state whatever its layers (the prompt path halves its chunk until
// the buffers fit, so this is the floor a run needs, not what it spends)
constexpr uint64_t kSplitPromptFloor = 1ull << 30;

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

}  // namespace

// ---- gpu-mode split: the layer split's hooks (model/split_hooks.hpp)

model::SplitSpec DsModel::split_spec(const model::GpuCards& c) const {
    const Geometry& g = pack_.geo;
    // the cut is planned at the context the run will size: --max-context, or the shared default; a layer's ring and caches
    // count for one conversation (the slots beside it take theirs from each card's KV pool as they run)
    const int64_t want = req_ && req_->max_context > 0 ? req_->max_context : ctxp_default();
    model::SplitSpec s;
    for (int l = 0; l < g.n_layers; ++l) {
        uint64_t bytes = 0;
        for (const auto& [name, t] : pack_.tensors)
            if (model::pack_json::tensor_layer(name) == l) bytes += tensor_dev_bytes(name, t, router_stored_bf16(name, t));
        bytes += layer_cache_bytes(g, l, want, cache_format_);
        s.layer.push_back(bytes);
    }
    // what each card holds whatever its layers: the head side's global tensors, the decode indexer workspace,
    // the drafter on its card, and the prompt buffers' floor on both
    uint64_t head_side = 0;
    uint64_t card0_side = 0;
    for (const auto& [name, t] : pack_.tensors)
        if (model::pack_json::tensor_layer(name) < 0 && name != "token_embd.weight" && name != "per_layer_token_embd.weight")
            head_side += tensor_dev_bytes(name, t, router_stored_bf16(name, t));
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
    if (c.diag_cut <= 0 && std::getenv("LAB_CUT") == nullptr && c.cards.size() == 2 && c.cards[0].device != c.cards[1].device && n_moe > 0 && room_total > base_total) {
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
    std::vector<int> cuts = ctxp::split_cuts(g.n_layers);
    // lab: LAB_CUT at a later index source: the last kv source's rows are copied to the second card, and that layer makes its own selection from the first card's candidate lists
    if (std::getenv("LAB_CUT") != nullptr && wanted < g.n_layers && wanted > ctxp::kSplitCuts[3] && index_source(wanted) == wanted) cuts.push_back(wanted);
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
    ctxp::mean_expert_slot_bytes(layer_avg_blob, cut_l, expert_slot_bytes);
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

}  // namespace basalt::models::deepseek41
