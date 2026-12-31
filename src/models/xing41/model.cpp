// src/models/xing41/model.cpp - loads a Xing4.1-Flash pack onto 1 GPU, peer GPUs, or 2 split GPUs and creates 1..8 sessions.
#include "models/xing41/model.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/card_link.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/stq_dense.hpp"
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
#include "models/xing41/stq_peer_prefill.hpp"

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
constexpr uint64_t kSplitFetchReserve = 256ull << 20;
constexpr uint64_t kMtpVramSplit = 216ull << 20;    // ~216 MiB on split head card (16 NVFP4 or ~36 STQ 2.0 bpw MTP experts)
constexpr uint64_t kMtpVramRoomy = 432ull << 20;    // ~432 MiB on >= 24 GB single/peer GPUs
constexpr int kMtpMaxAutoExperts = 64;
constexpr int kAdmitUses = 2;
constexpr int kClaimsPerRow = 128;
constexpr int kVictimHalfLife = 256;
constexpr int kAdmitMargin = 2;

}  // namespace

XingModel::XingModel() = default;

XingModel::~XingModel() {
    for (int c = 0; c < cards(); ++c) {
        if (stream_[c]) {
            const core::OnDevice here(card_dev_[c]);
            cudaStreamSynchronize(stream_[c]);
        }
    }
    for (int c = 0; c < 2; ++c) {
        if (forward_[c]) {
            const core::OnDevice here(card_dev_[c]);
            forward_[c].reset();
        }
    }
    if (h_handoff_x_) cudaFreeHost(h_handoff_x_);
    if (h_handoff_sel_) cudaFreeHost(h_handoff_sel_);
    if (handoff_ev_) {
        const core::OnDevice on0(card_dev_[0]);
        cudaEventDestroy(handoff_ev_);
    }
    if (handoff_read_ev_) {
        const core::OnDevice on1(card_dev_[1]);
        cudaEventDestroy(handoff_read_ev_);
    }
    // Release tiers before freeing pinned host buffers they write into.
    if (draft_tier_) {
        const core::OnDevice here(card_dev_[head_card()]);
        draft_tier_.reset();
    }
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
    if (h_mtp_rows_) cudaFreeHost(h_mtp_rows_);
    for (int c = 0; c < 2; ++c) {
        if (stream_[c]) {
            const core::OnDevice here(card_dev_[c]);
            cudaStreamDestroy(stream_[c]);
            stream_[c] = nullptr;
        }
    }
    if (read_fd_ >= 0) platform::close_fd(read_fd_);
}

int XingModel::host_vmm_layer_count() const {
    int n = 0;
    for (uint8_t v : layer_host_vmm_) {
        if (v) ++n;
    }
    return n;
}

double XingModel::vram_expert_coverage() const {
    const int64_t total = (int64_t) total_moe_layers_ * (int64_t) pack_.geo.n_expert;
    if (total <= 0) return 1.0;
    int64_t open_slots = 0;
    for (int c = 0; c < cards(); ++c) {
        if (tier_[c]) open_slots += tier_[c]->gpu_slots();
    }
    return std::min(1.0, (double) open_slots / (double) total);
}

XingForward* XingModel::forward(int card, std::string& err) {
    if (!fwd_err_.empty()) {
        err = fwd_err_;
        return nullptr;
    }
    if (!forward_[card]) {
        std::string e;
        auto f = std::make_unique<XingForward>(*this, card, e);
        if (!e.empty()) {
            fwd_err_ = e;
            err = e;
            return nullptr;
        }
        forward_[card] = std::move(f);
    }
    return forward_[card].get();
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
    const bool kv_on_host = req_.kv_host_vmm;

    model::SplitSpec s;
    for (int l = 0; l < g.n_layers; ++l) {
        uint64_t bytes =
            kv_on_host ? 0 : (cl.kv_layer_bytes(ctx) + (g.is_full_indexer(l) ? cl.idx_layer_bytes(ctx) : 0));
        for (const auto& [name, t] : pack_.tensors) {
            if (model::pack_json::tensor_layer(name) == l) bytes += t.bytes;
        }
        s.layer.push_back(bytes);
    }

    uint64_t head_side = (uint64_t) std::max(num_slots_, 1) * (uint64_t) g.n_vocab * sizeof(float);
    for (const auto& [name, t] : pack_.tensors) {
        if (name == "token_embd.weight") continue;
        if (model::pack_json::tensor_layer(name) < 0) head_side += t.bytes;
    }
    if (mtp_enabled()) {
        for (const auto& [name, t] : pack_.mtp.tensors) head_side += t.bytes;
        const uint64_t mtp_budget = std::max((uint64_t) g.n_used * pack_.mtp.experts.blob_bytes,
            std::min(kMtpVramSplit, (uint64_t) std::min(g.n_expert, kMtpMaxAutoExperts) * pack_.mtp.experts.blob_bytes));
        head_side += (kv_on_host ? 0 : cl.mtp_bytes(ctx)) + mtp_budget;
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
        const uint64_t raw = planning_ ? card.free :
            (core::gpu_mem_info(&free_b, &total_b) == cudaSuccess ? (uint64_t) free_b : 0);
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
        if (has_experts(l)) wsum += (double) pack_.experts[(size_t) l].total_bytes(g.n_expert);
    }
    if (c.diag_cut <= 0 && c.cards.size() == 2 && c.cards[0].device != c.cards[1].device &&
        wsum > 0.0 && room_total > base_total) {
        const double expert_budget = (double) ((room_total - base_total) * 3 / 4);
        for (int l = 0; l < g.n_layers; ++l) {
            if (!has_experts(l)) continue;
            const uint64_t full_e = pack_.experts[(size_t) l].total_bytes(g.n_expert);
            const uint64_t want_e = (uint64_t) (expert_budget * ((double) full_e / wsum));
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
    if (planning_) return true;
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
        d.dense_stq = t.dense_stq;
        d.stq_rate_n = t.stq_rate_n;
        d.stq_window = t.stq_window;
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

    if (mtp_enabled()) {
        const int hcard = head_card();
        const int hdev = card_device(hcard);
        const core::OnDevice here(hdev);
        uint64_t mtp_dense = 0;
        for (const auto& [name, t] : pack_.mtp.tensors) {
            DevTensor d;
            d.name = name;
            d.device = hdev;
            d.type = t.type;
            d.bytes = t.bytes;
            d.shape = t.shape;
            d.dense_stq = t.dense_stq;
            d.stq_rate_n = t.stq_rate_n;
            d.stq_window = t.stq_window;
            if (cudaMalloc(&d.ptr, (size_t) d.bytes) != cudaSuccess) {
                err = "out of device memory loading MTP tensor " + name + " on CUDA" + std::to_string(hdev);
                return false;
            }
            core::LoadItem it;
            it.file = dense_file;
            it.off = t.offset;
            it.bytes = t.bytes;
            it.dev = d.ptr;
            it.device = hdev;
            it.conv = core::Conv::Copy;
            reads.add(it);
            total[hcard] += d.bytes;
            mtp_dense += d.bytes;
            dev_.emplace(name, std::move(d));
        }
        basalt::log::info("basalt xing41", "Layer-%d MTP drafter: %zu dense tensors (%.2f MiB on CUDA%d)",
                          pack_.mtp.layer, pack_.mtp.tensors.size(), (double) mtp_dense / 1048576.0, hdev);
    }

    // Upload the 32-float YaRN inverse-frequency table onto every active card and prepare dense STQ kernels if used.
    const RopeTable rt = make_yarn_rope_table(g.qk_rope, g.rope_theta, g.yarn_factor, g.yarn_orig_ctx,
                                              g.yarn_beta_fast, g.yarn_beta_slow);
    for (int c = 0; c < cards(); ++c) {
        const core::OnDevice here(card_device(c));
        if (cudaMalloc(reinterpret_cast<void**>(&d_rope_step_[c]), sizeof(rt.step)) != cudaSuccess ||
            cudaMemcpy(d_rope_step_[c], rt.step, sizeof(rt.step), cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "failed to upload YaRN rope table on CUDA" + std::to_string(card_device(c));
            return false;
        }
        if (pack_.has_dense_stq) kernels::stq_dense_prepare_device();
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
    auto check_one_layer = [&](const ExpertLayer& e, const std::string& label, kernels::NativeExpertLayout& out_lay,
                               bool& is_stq) -> bool {
        is_stq = basalt::models::xing41::is_stq_layer(e);
        if (is_stq) {
            const int check_n = e.has_per_expert() ? g.n_expert : 1;
            for (int i = 0; i < check_n; ++i) {
                const int gu = e.gu_type_of(i);
                const int dn = e.d_type_of(i);
                if (!kernels::exl3_expert_supported(gu, dn, g.n_embd, g.n_ff_exp)) {
                    err = "xing41: " + label + " expert " + std::to_string(i) + " STQ/EXL3 types " +
                          std::to_string(gu) + "/" + std::to_string(dn) + " not supported for (" +
                          std::to_string(g.n_embd) + " x " + std::to_string(g.n_ff_exp) + ")";
                    return false;
                }
                const kernels::NativeExpertLayout Lb = kernels::exl3_expert_layout(gu, dn, g.n_embd, g.n_ff_exp);
                if (Lb.bytes != e.blob_size(i)) {
                    err = "xing41: " + label + " expert " + std::to_string(i) + " blob is " +
                          std::to_string(e.blob_size(i)) + " bytes; expected " + std::to_string(Lb.bytes);
                    return false;
                }
            }
            out_lay = kernels::exl3_expert_layout(e.gu_type, e.d_type, g.n_embd, g.n_ff_exp);
            return true;
        }
        const std::string types = std::string(ggml_type_name((uint32_t) e.gu_type)) + " gate/up, " +
                                  ggml_type_name((uint32_t) e.d_type) + " down";
        if (!kernels::native_expert_supported(e.gu_type, e.d_type, g.n_embd, g.n_ff_exp)) {
            err = "xing41: " + label + " (" + types + ", " + std::to_string(g.n_embd) + " x " +
                  std::to_string(g.n_ff_exp) + ") has no native grouped kernel";
            return false;
        }
        const kernels::NativeExpertLayout L =
            kernels::native_expert_layout(e.gu_type, e.d_type, g.n_embd, g.n_ff_exp, 0.0f);
        if (L.bytes != e.blob_bytes) {
            err = "xing41: " + label + " blob is " + std::to_string(e.blob_bytes) + " bytes; expected " +
                  std::to_string(L.bytes) + " for " + types;
            return false;
        }
        out_lay = L;
        return true;
    };

    has_stq_layers_ = false;
    mtp_is_stq_ = false;
    elayouts_.assign((size_t) g.n_layers, {});
    for (int l = 0; l < g.n_layers; ++l) {
        if (!has_experts(l)) continue;
        bool stq_l = false;
        if (!check_one_layer(pack_.experts[(size_t) l], "layer " + std::to_string(l), elayouts_[(size_t) l], stq_l)) {
            return false;
        }
        has_stq_layers_ = has_stq_layers_ || stq_l;
    }
    if (pack_.mtp.present) {
        if (!check_one_layer(pack_.mtp.experts, "MTP layer", mtp_elayout_, mtp_is_stq_)) return false;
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
    bool card_has_mmq = false;
    bool card_has_stq = false;
    uint64_t max_stq_blob = 0;
    for (int l = l_lo; l < l_hi; ++l) {
        if (!has_experts(l)) continue;
        const ExpertLayer& e = pack_.experts[(size_t) l];
        core::ExpertTierSpec::Layer lay;
        lay.gu_type = e.gu_type;
        lay.d_type = e.d_type;
        lay.offset = e.offset;
        lay.blob_bytes = e.blob_bytes;
        lay.clamp = 0.0f;
        if (e.has_per_expert()) {
            lay.expert_gu_type = e.expert_gu_type;
            lay.expert_up_type = e.expert_gu_type;
            lay.expert_d_type = e.expert_d_type;
            lay.expert_offset = e.expert_off;
            lay.expert_bytes = e.expert_bytes;
        }
        if (basalt::models::xing41::is_stq_layer(e)) {
            card_has_stq = true;
            max_stq_blob = std::max(max_stq_blob, e.blob_bytes);
        } else {
            card_has_mmq = true;
        }
        s.layers.push_back(std::move(lay));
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
        if (!planning_ && !split_pool_) {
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
    s.shared_ram_ok = true;
    s.admit_uses = kAdmitUses;
    s.claims_per_row = kClaimsPerRow;
    s.victim_half_life = kVictimHalfLife;
    s.admit_margin = kAdmitMargin;
    if (!split() && prompt_moe_usable(pack_)) {
        if (card_has_mmq) {
            s.share_stride = prompt_stage_stride(pack_);
            s.share_max_tokens = kMaxPrefillChunk;
        }
        if (card_has_stq && req_.gpus.cards.size() > 1) {
            StqPeerPrefill::Dims sp;
            sp.n_embd = g.n_embd;
            sp.n_ff = g.n_ff_exp;
            sp.max_tokens = kMaxPrefillChunk;
            sp.max_rows = (int64_t) kMaxPrefillChunk * g.n_used;
            sp.max_blob_bytes = max_stq_blob;
            s.peer_prefill_reserve_bytes = StqPeerPrefill::min_reserve_bytes(sp);
        }
    }
    return s;
}

uint64_t XingModel::mtp_start_bytes(uint64_t context) const {
    const auto& g = geo();
    const CacheLayout cl = CacheLayout::from_geo(g, kv_fp8_);
    uint64_t main_dense = 0, mtp_dense = 0, min_copies = 0;
    for (const auto& [name, t] : pack_.tensors) {
        if (name != "token_embd.weight") main_dense += t.bytes;
    }
    for (const auto& [name, t] : pack_.mtp.tensors) mtp_dense += t.bytes;
    for (const ExpertLayer& e : pack_.experts) {
        if (e.blob_bytes != 0) min_copies += (uint64_t) g.n_used * e.blob_bytes;
    }
    const uint64_t kv_need = req_.kv_host_vmm ? 0 : (cl.total_bytes((uint64_t) context) + cl.mtp_bytes((uint64_t) context));
    const uint64_t vres = (uint64_t) std::max(req_.vram_reserve_mib, kScratchReserveMib + 16) << 20;
    return main_dense + kv_need + min_copies + kModuleRoom + vres + mtp_dense + (768ull << 20);
}

int XingModel::draft_slots(int card, uint64_t free) const {
    if (!mtp_enabled() || card != head_card()) return 0;
    const uint64_t budget = free < (8ull << 30) ? 0 :
        (split() || free < (12ull << 30) ? kMtpVramSplit : kMtpVramRoomy);
    const uint64_t blob = std::max<uint64_t>(pack_.mtp.experts.blob_bytes, 1);
    const int cap = std::min(geo().n_expert, kMtpMaxAutoExperts);
    return std::max(geo().n_used, (int) std::min<uint64_t>(budget / blob, (uint64_t) cap));
}

core::ExpertTier::Reserve XingModel::tier_reserve(int c, int mtp_vram_exp) const {
    const uint64_t ctx = context_;
    const int win_full = (int) std::min<uint64_t>(kMaxPrefillChunk, ctx);
    const int win_short = (int) std::min<uint64_t>(kShortPrefillChunk, ctx);
    const uint64_t split_fetch = (split() && wide_windows_asked()) ? kSplitFetchReserve : 0;
    const uint64_t mtp_room = (uint64_t) mtp_vram_exp * pack_.mtp.experts.blob_bytes;
    core::ExpertTier::Reserve r;
    r.copies = cache_bytes_[c] + kModuleRoom + split_fetch + mtp_room;
    r.homes = cache_bytes_[c] + xing41_window_bytes(pack_, (uint64_t) ctx, win_full) + kWindowMargin + kModuleRoom +
              mtp_room;
    r.beside_homes = xing41_window_bytes(pack_, (uint64_t) ctx, win_short) + kWindowMargin + kFetchScratchReserve +
                     mtp_room;
    r.modules = kModuleRoom;
    r.caches = cache_bytes_[c];
    return r;
}

core::KvFloorShape XingModel::tier_floor(int c, const core::ExpertTierSpec& spec, const core::ExpertTier::Reserve& r) const {
    auto shape = kv_floor_shape(c, core::vmm::supported() ? core::vmm::granularity() : 1);
    shape.after = core::ExpertTier::least_free(spec, r) - r.caches;
    return shape;
}

int XingModel::reserve_mib() const {
    const int own_mib = (int) (footprint_[0] >> 20);
    const auto reserve = program::resolve_vram_reserve(req_.vram_reserve_given, req_.vram_reserve_mib, 0, kScratchReserveMib + own_mib);
    if (!planning_) program::log_vram_reserve("basalt xing41", reserve);
    return reserve.mib;
}

bool XingModel::ensure_tiers(core::LoadPlan& reads, std::string& err) {
    const Geometry& g = pack_.geo;
    req_.vram_reserve_mib = reserve_mib();

    const int64_t ctx = req_.max_context > 0 ? req_.max_context : std::max<int64_t>(g.context_length, 1024);
    const int win_full = (int) std::min<int64_t>(kMaxPrefillChunk, std::max<int64_t>(ctx, 1));
    const int win_short = (int) std::min<int64_t>(kShortPrefillChunk, std::max<int64_t>(ctx, 1));

    tier_idx_.assign((size_t) g.n_layers, -1);
    total_moe_layers_ = 0;
    for (int l = 0; l < g.n_layers; ++l) {
        if (has_experts(l)) ++total_moe_layers_;
    }
    // Decide both cards before either tier opens, so a refusal names the floor the entire split can hold.
    for (int c = 0; c < cards(); ++c) {
        const core::OnDevice here(card_device(c));
        if (mtp_enabled() && c == head_card()) {
            size_t fb = 0, tb = 0;
            mtp_vram_experts_ = draft_slots(c, core::gpu_mem_info(&fb, &tb) == cudaSuccess ? fb : 0);
        }
        if (!req_.kv_floor) continue;
        const auto r = tier_reserve(c, c == head_card() ? mtp_vram_experts_ : 0);
        const auto shape = tier_floor(c, tier_spec(c), r);
        auto& shared = kv_pool_[c];
        if (!core::hold_kv_floor(shared, req_.kv_floor, shape, shared.pool.budget(), err, true)) return false;
    }
    if (req_.kv_floor) {
        std::vector<core::KvFloorCheck> floors;
        for (int c = 0; c < cards(); ++c) floors.push_back({&kv_pool_[c], 0});
        if (!core::check_kv_floors(floors, err)) return false;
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

        const auto r = tier_reserve(c, c == head_card() ? mtp_vram_experts_ : 0);
        auto spec = tier_spec(c);
        spec.kv_floor_bytes = kv_pool_[c].reservoir.floor_bytes();
        spec.kv_floor_one_conv = kv_pool_[c].floor_one_conv;
        tier_[c] = std::make_shared<core::ExpertTier>(spec);
        if (!tier_[c]->open(r, h_rows_[c], reads, err)) {
            tier_[c].reset();
            return false;
        }
    }

    if (mtp_enabled() && !draft_tier_) {
        const int hc = head_card();
        const core::OnDevice here(card_device(hc));
        constexpr unsigned kPinned = cudaHostAllocMapped | cudaHostAllocPortable;
        const size_t rows_bytes = (size_t) kExpertRows * (size_t) g.n_used * (size_t) g.n_embd * sizeof(float);
        if (cudaHostAlloc(reinterpret_cast<void**>(&h_mtp_rows_), rows_bytes, kPinned) != cudaSuccess ||
            cudaHostGetDevicePointer(reinterpret_cast<void**>(&h_mtp_rows_dev_), h_mtp_rows_, 0) != cudaSuccess) {
            err = "cannot allocate pinned MTP expert rows";
            return false;
        }
        core::ExpertTierSpec ds;
        ds.area = "basalt xing41 mtp";
        ds.name = "xing41-mtp";
        ds.n_expert = g.n_expert;
        ds.top_k = g.n_used;
        ds.n_embd = g.n_embd;
        ds.n_ff = g.n_ff_exp;
        const ExpertLayer& me = pack_.mtp.experts;
        core::ExpertTierSpec::Layer mlay;
        mlay.gu_type = me.gu_type;
        mlay.d_type = me.d_type;
        mlay.offset = 0;
        mlay.blob_bytes = me.blob_bytes;
        mlay.clamp = 0.0f;
        if (me.has_per_expert()) {
            mlay.expert_gu_type = me.expert_gu_type;
            mlay.expert_up_type = me.expert_gu_type;
            mlay.expert_d_type = me.expert_d_type;
            mlay.expert_offset = me.expert_off;
            mlay.expert_bytes = me.expert_bytes;
        }
        ds.layers.push_back(std::move(mlay));
        ds.n_layers = 1;
        ds.path = path_;
        ds.fd = read_fd_;
        ds.range = pack_.mtp.experts_range;
        ds.gpus.mode = program::GpuMode::One;
        ds.gpus.cards.push_back({});
        ds.gpus.cards.back().device = card_device(hc);
        ds.vram_reserve_mib = req_.vram_reserve_mib;
        if (tier_[hc] && tier_[hc]->pool_shared()) {
            ds.shared_pool = tier_[hc]->pool_shared();
        } else {
            ds.pool_workers = req_.pool_workers;
            ds.pool_affinity = req_.pool_affinity;
            ds.pool_affinity_given = req_.pool_affinity_given;
        }
        ds.lend_segment = 0;
        ds.fetch_scratch = 0;
        ds.diag_tier_vram = mtp_vram_experts_;
        ds.diag_tier_frozen = req_.diag_tier_frozen;
        ds.kv_floor_bytes = kv_pool_[hc].reservoir.floor_bytes();
        ds.kv_floor_one_conv = kv_pool_[hc].floor_one_conv;
        ds.admit_uses = 1;
        ds.claims_per_row = 32;
        ds.victim_half_life = 128;
        ds.admit_margin = 1;

        draft_tier_ = std::make_shared<core::ExpertTier>(ds);
        const uint64_t split_fetch = (split() && wide_windows_asked()) ? kSplitFetchReserve : 0;
        core::ExpertTier::Reserve dr;
        dr.copies = cache_bytes_[hc] + kModuleRoom + split_fetch;
        dr.homes = cache_bytes_[hc] + xing41_window_bytes(pack_, (uint64_t) ctx, win_full) + kWindowMargin +
                   kModuleRoom;
        dr.beside_homes = xing41_window_bytes(pack_, (uint64_t) ctx, win_short) + kWindowMargin + kFetchScratchReserve;
        dr.modules = kModuleRoom;
        dr.caches = cache_bytes_[hc];
        if (!draft_tier_->open(dr, h_mtp_rows_, reads, err)) {
            draft_tier_.reset();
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
    num_slots_ = std::clamp(req.sessions, 1, kExpertRows);
    req_.sessions = num_slots_;
    req_.max_context = context;
    context_ = (uint64_t) context;
    mtp_active_ = pack_.mtp.present && req_.spec >= 2 && req_.draft;

    if (req.gpus.mode == program::GpuMode::Split && req.gpus.cards.size() >= 2) {
        if (req.expert_cache > 0) {
            return {model::Status::Error,
                    "xing41: gpu-mode split does not support --expert-cache (both cards would cap their tiers)"};
        }
        if (!split_open(req.gpus, err)) return {model::Status::Error, "xing41: " + err};
    }

    for (int c = 0; c < cards(); ++c) {
        const core::OnDevice here(card_device(c));
        const cudaError_t e_st = cudaStreamCreate(&stream_[c]);
        if (e_st != cudaSuccess) {
            return {model::Status::Error,
                    std::string("xing41: cudaStreamCreate failed: ") + cudaGetErrorString(e_st)};
        }
    }
    if (cards() == 2) {
        {
            const core::OnDevice on0(card_dev_[0]);
            if (cudaEventCreateWithFlags(&handoff_ev_, cudaEventDisableTiming) != cudaSuccess)
                return {model::Status::Error, "xing41: failed to create split handoff event"};
        }
        {
            const core::OnDevice on1(card_dev_[1]);
            if (cudaEventCreateWithFlags(&handoff_read_ev_, cudaEventDisableTiming) != cudaSuccess)
                return {model::Status::Error, "xing41: failed to create split handoff-read event"};
        }
    }

    // On single/peer 16 GB cards where main dense weights + KV + minimum top_k expert copies leave no headroom for
    // Layer-45 MTP (~210 MiB dense + MTP KV), disable MTP cleanly instead of failing tier allocation with OOM.
    if (mtp_active_ && !split()) {
        const core::OnDevice here(card_device(head_card()));
        size_t fb = 0, tb = 0;
        if (core::gpu_mem_info(&fb, &tb) == cudaSuccess) {
            const uint64_t need = mtp_start_bytes((uint64_t) context);
            if ((uint64_t) fb < need) {
                mtp_active_ = false;
                basalt::log::info("basalt xing41",
                                  "Layer-%d MTP drafter off on CUDA%d (%.2f GiB free < %.2f GiB needed beside main model; "
                                  "use --gpu-mode split, --kv-resident host, or smaller --max-context to enable MTP)",
                                  pack_.mtp.layer, card_device(head_card()), (double) fb / (double) (1ull << 30),
                                  (double) need / (double) (1ull << 30));
            }
        }
    }

    if (!load_dense_weights(reads, err)) return {model::Status::Error, "xing41: " + err};

    for (int c = 0; c < cards(); ++c) {
        footprint_[c] = xing41_forward_footprint_bytes(g, pack_);
    }
    if (!plan_kv_residency((uint64_t) context, err)) return {model::Status::Error, "xing41: " + err};
    if (!ensure_tiers(reads, err)) return {model::Status::Error, "xing41: " + err};

    for (int i = 0; i < num_slots_; ++i) {
        std::unique_ptr<model::ModelSession> s = make_session_impl(*this, (uint64_t) context, kv_fp8_, err);
        if (!s) return {model::Status::Error, err};
        sessions.push_back(std::move(s));
    }
    return {};
}

model::Result XingModel::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>&) {
    std::string err;
    for (int c = 0; c < cards(); ++c) {
        if (!tier_[c]) continue;
        const core::OnDevice here(card_device(c));
        if (!tier_[c]->attach(err)) return {model::Status::Error, "xing41: " + err};
    }
    if (draft_tier_) {
        const core::OnDevice here(card_device(head_card()));
        if (!draft_tier_->attach(err)) return {model::Status::Error, "xing41 mtp: " + err};
    }
    return {};
}

}  // namespace basalt::models::xing41
