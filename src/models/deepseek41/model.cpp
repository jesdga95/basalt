// src/models/deepseek41/model.cpp - loads a DeepSeek-V4.1 pack onto the GPU.
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/core/cuda_cc.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/tier_policy.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/ram_load.hpp"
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
#include "basalt/platform/file.hpp"
#include "basalt/kernels/cpu/fitq_cpu.hpp"
#include "basalt/kernels/fitq_kernels.hpp"
#include "basalt/kernels/fitq_vhead.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/platform/memory.hpp"
#include "models/deepseek41/attn_batch.hpp"
#include "models/deepseek41/context_policy.hpp"
#include "models/deepseek41/dspark.hpp"
#include "models/deepseek41/dspark_kernels.hpp"
#include "models/deepseek41/prefill.hpp"
#include "models/deepseek41/prefill_ffn.hpp"
#include "models/deepseek41/session.hpp"
#include "models/deepseek41/stq_peer_prefill.hpp"
#include "basalt/prefill/moe_stq.hpp"
#include "models/deepseek41/vhead_policy.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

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
// The 40 MoE layers' decode routing demand: damped 0.5 + 0.5 * ratio and mean-normalized to 1.000. Early layers (0-2),
// the midpoint layers (19, 23), and the final layers (37-39) receive more main-card copies than quiet valleys (6-10, 24-29).
constexpr float kLayerSlotWeights[40] = {
    1.259f, 1.213f, 1.133f, 1.030f, 1.083f, 1.019f, 0.905f, 0.902f,
    0.927f, 0.878f, 0.889f, 0.946f, 0.992f, 1.065f, 0.921f, 1.098f,
    0.911f, 0.966f, 0.964f, 1.248f, 0.962f, 0.986f, 0.958f, 1.186f,
    0.885f, 0.868f, 0.892f, 1.036f, 0.874f, 0.899f, 0.962f, 0.949f,
    0.956f, 0.980f, 1.012f, 0.989f, 1.017f, 1.070f, 1.076f, 1.096f,
};

// The drafter's MXFP4 tensor type (its block geometry: dspark_kernels.hpp).
constexpr int kMxfp4 = 39;

}  // namespace

uint64_t tensor_dev_bytes(const std::string& name, const TensorRef& t, bool exact_bf16_router) {
    if (name == "token_embd.weight" || name == "per_layer_token_embd.weight") return 0;
    if (t.type == 0 && exact_bf16_router && is_router_weight(name)) return t.bytes / 2;
    return t.bytes;
}

bool dspark_weight_bytes(const Pack& pack, int draft_experts, const std::string& profile_dir, uint64_t& bytes,
                         std::string& err, uint64_t* host_pinned) {
    bytes = 0;
    if (host_pinned) *host_pinned = 0;
    if (pack.dspark.empty() || pack.dspark.bytes == 0) return true;   // the pack carries none
    const std::string ranking = dspark_ranking_path(profile_dir);
    uint64_t rbytes = 0;
    const int keep = draft_experts > 0 && !ranking.empty() && platform::file_size(ranking, rbytes) && rbytes > 0 ? draft_experts : 0;
    try {
        GgufFile g(pack.dspark.path, pack.dspark.offset, pack.dspark.bytes);
        for (const TensorInfo& t : g.tensors()) {
            if (t.name == "markov_w1.weight" && t.type == 30) {
                if (host_pinned) *host_pinned += tensor_payload_bytes(t);
                continue;
            }
            uint64_t b = t.type == kMxfp4 ? t.elements() / (uint64_t) kMxfp4BlockElems * (uint64_t) kMxfp4BlockBytes : tensor_payload_bytes(t);
            if (keep > 0 && t.name.find("_exps.") != std::string::npos && !t.shape.empty() && t.shape.back() > (uint64_t) keep)
                b = b / t.shape.back() * (uint64_t) keep;
            bytes += b + (t.type == kMxfp4 ? (uint64_t) kMxfp4Pad : 0);
        }
    } catch (const std::exception& e) {
        err = std::string("the drafter's section: ") + e.what();
        return false;
    }
    return true;
}

void DsModel::clear_shared_prefill() const {
    shared_prefill_.reset();
    for (int c = 0; c < 2; ++c) {
        if (shared_attn_batch_[(size_t) c]) {
            core::OnDevice here(card_device(c));
            shared_attn_batch_[(size_t) c].reset();
        }
        shared_attn_batch_cap_[(size_t) c] = 0;
    }
}

DsModel::~DsModel() {
    clear_shared_prefill();
    if (vhead_proxy_ || vhead_ws_) {
        core::OnDevice here(card_device(head_card()));
        if (vhead_proxy_) cudaFree(vhead_proxy_);
        if (vhead_ws_) cudaFree(vhead_ws_);
    }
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
        if (kernels::cpu::fitq_dense_supported(t.type)) {
            if (t.bytes < sizeof(kernels::cpu::FitqMatHeader) ||
                !platform::pread_all(embd_fd_, &d.fitq_hdr, sizeof(d.fitq_hdr), t.offset) ||
                d.fitq_hdr.magic != kernels::cpu::kFitqMatMagic) {
                err = "deepseek41: invalid FITQ2 header in " + name;
                return false;
            }
        }
        // Keep BF16 routers natively in BF16 and narrow verified exact-BF16 F32 routers via Bf16High.
        const bool narrow_router = t.type == 0 && router_bf16_.count(name) != 0;
        if (narrow_router) {
            d.type = 30;
            d.bytes = t.bytes / 2;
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
        it.conv = narrow_router ? core::Conv::Bf16High : core::Conv::Copy;
        plan.add(it);
        total += d.bytes;
        dev_.emplace(name, std::move(d));
    }
    basalt::log::info("basalt deepseek41", "%zu dense tensors, %.2f GiB on the GPU", dev_.size(),
                 (double) total / (1024.0 * 1024.0 * 1024.0));

    // Check per-layer FITQ2 shared gate/up sign_in equality once at load time (enables fused pair + single A8 quant).
    sh_gu_same_sign_in_.assign((size_t) pack_.geo.n_layers, 0);
    for (int il = 0; il < pack_.geo.n_layers; ++il) {
        const std::string pfx = "blk." + std::to_string(il) + ".";
        const auto gi = pack_.tensors.find(pfx + "ffn_gate_shexp.weight");
        const auto ui = pack_.tensors.find(pfx + "ffn_up_shexp.weight");
        const DevTensor* gd = tensor(il, "ffn_gate_shexp.weight");
        const DevTensor* ud = tensor(il, "ffn_up_shexp.weight");
        if (gi == pack_.tensors.end() || ui == pack_.tensors.end() || !gd || !ud) continue;
        if (!kernels::cpu::fitq_dense_supported(gd->type) || gd->type != ud->type) continue;
        if (gd->fitq_hdr.rot_in != ud->fitq_hdr.rot_in || gd->fitq_hdr.n_in != ud->fitq_hdr.n_in ||
            gd->fitq_hdr.n_out != ud->fitq_hdr.n_out) continue;
        if (gd->fitq_hdr.rot_in <= 1) {
            sh_gu_same_sign_in_[(size_t) il] = 1;
            continue;
        }
        const size_t sb = kernels::cpu::fitq_sign_bytes((int) gd->fitq_hdr.n_in);
        const size_t goff = kernels::cpu::fitq_dense_sign_in_off(gd->type, gd->fitq_hdr.n_in, gd->fitq_hdr.n_out);
        const size_t uoff = kernels::cpu::fitq_dense_sign_in_off(ud->type, ud->fitq_hdr.n_in, ud->fitq_hdr.n_out);
        std::vector<uint8_t> gb(sb), ub(sb);
        if (goff + sb <= gi->second.bytes && uoff + sb <= ui->second.bytes &&
            platform::pread_all(embd_fd_, gb.data(), sb, gi->second.offset + goff) &&
            platform::pread_all(embd_fd_, ub.data(), sb, ui->second.offset + uoff) && gb == ub) {
            sh_gu_same_sign_in_[(size_t) il] = 1;
        }
    }

    if (pack_.engram.present) {
        engram_ = std::make_unique<ngram::PleReader>();
        const EngramInfo& e = pack_.engram;
        // under --ple-io ram its RAM is taken and held here, before the context and the tier are sized, and its bytes
        // are a part of the start's one pass
        if (ple_ram) {
            if (!engram_ram_.open(e.path, e.file_offset, e.rows * (uint64_t) e.row_bytes, core::RamTable::kNgramPart, plan, err) ||
                !engram_->open_ram(engram_ram_.data(), e.rows, err, e.row_bytes))
                return false;
        } else {
            const auto cache_rows = (uint32_t) tiers_.ple_row_cache;
            bool known = false;
            const uint64_t budget = platform::ram_budget(&known, /*pinned=*/false);
            if (known && ngram::PleReader::cache_index_bytes(cache_rows) > budget) {
                err = "not enough RAM for --ple-row-cache";
                return false;
            }
            if (!engram_->open(e.path, e.file_offset, e.rows, 256, cache_rows, err, e.row_bytes)) return false;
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
    s.path = pack_.experts_range.path;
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
    s.peer_reserves_mib = tiers_.peer_reserves_mib;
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
    s.learn_profile = !tiers_.expert_profile_save.empty();
    if (cards() > 1) {
        s.profile_layers = g.n_layers;
        s.profile_layer_lo = lo;
    }
    // For compact IQ and STQ/EXL3 experts the GPU stages ready RAM misses over PCIe through non-evicting scratch under
    // the adaptive PCIe/CPU split while the CPU handles its share; the two divide the file reads as they land.
    const auto compact_iq = [](int type) {
        return type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M || type == GGML_TYPE_IQ2_XXS ||
               type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S;
    };
    const bool all_stq = !pack_.experts.empty() && std::all_of(pack_.experts.begin(), pack_.experts.end(), layer_is_trellis);
    s.fetch_spill_hits = gpus_.cards.size() <= 1 && (all_stq || std::all_of(s.layers.begin(), s.layers.end(), [&](const auto& layer) {
        return layer.expert_gu_type.empty() && compact_iq(layer.gu_type) && compact_iq(layer.d_type);
    }));
    s.claims_per_row = kClaimsPerRow;
    s.victim_half_life = kVictimHalfLife;
    s.admit_margin = kAdmitMargin;
    s.shared_ram_ok = true;  // pool replicas may share one canonical RAM expert region (ExpertTier gates it)
    s.lend_segment = 128ull << 20;
    if (g.n_layers == 40 && s.n_expert == 384 && lo >= 0 && n > 0 && lo + n <= 40)
        s.layer_weights.assign(kLayerSlotWeights + lo, kLayerSlotWeights + lo + n);
    // Non-evicting flat byte-packed PCIe fetch scratch (~80 MiB/bank, 2 double-buffered banks allocated in attach()
    // strictly from post-slot headroom so permanent VRAM slots per layer are never reduced).
    uint64_t max_layer_blob = 0;
    for (const auto& tl : s.layers) max_layer_blob = std::max(max_layer_blob, tl.blob_bytes);
    if (max_layer_blob > 0)
        s.fetch_scratch = (int) std::clamp<uint64_t>((80ull << 20) / max_layer_blob, 6ull, 12ull);
    s.ring_pieces = prefillp::kRingPieces;
    // The STQ reader stages individual blobs in banks, not whole layers of MMQ groups.
    if (prefillp::stq_file_reader_allowed(cards(), s.gpus.mode != program::GpuMode::One, all_stq) && s.share_stride) {
        s.ring_pieces = prefillp::file_pieces(s.share_stride, platform::DirectFile::alignment());
        s.keep_direct = cards() == 1 && core::current_device_integrated();
        s.shared_direct = s.keep_direct && sessions() == 1 && s.expert_cache > 0;
        if (s.shared_direct) s.prompt_admit_margin = 1;
    }
    s.share_max_tokens = prefillp::kMaxChunk;
    // EXL3/STQ packs skip MMQ PeerShare and instead run parallel STQ peer prefill when a peer card has headroom.
    bool has_stq_layer = false;
    uint64_t max_stq_blob = 0;
    auto is_stq_type = [](int t) {
        return is_trellis_type(t);
    };
    for (const auto& tl : s.layers) {
        bool layer_stq = is_stq_type(tl.gu_type) || is_stq_type(tl.d_type);
        if (!layer_stq) {
            for (int t : tl.expert_gu_type)
                if (is_stq_type(t)) { layer_stq = true; break; }
        }
        if (!layer_stq) {
            for (int t : tl.expert_d_type)
                if (is_stq_type(t)) { layer_stq = true; break; }
        }
        if (!layer_stq) continue;
        has_stq_layer = true;
        max_stq_blob = std::max(max_stq_blob, tl.blob_bytes);
        for (uint64_t b : tl.expert_bytes) max_stq_blob = std::max(max_stq_blob, b);
    }
    if (has_stq_layer && s.share_max_tokens > 0) {
        StqPeerPrefill::Dims sp;
        sp.n_embd = g.n_embd;
        sp.n_ff = g.n_ff_exp;
        sp.max_tokens = s.share_max_tokens;
        sp.max_rows = (int64_t) s.share_max_tokens * g.n_used;
        sp.max_blob_bytes = max_stq_blob;
        s.peer_prefill_reserve_bytes = StqPeerPrefill::min_reserve_bytes(sp);
    }
    // Leave peer headroom for WDDM shared host VMM when default peer reserves would cap the RAM expert tier.
    if (cards() == 1 && gpus_.cards.size() == 2 && !tiers_.peer_reserve_given && tiers_.peer_reserves_mib.empty() &&
        tiers_.peer_reserve_mib == model::flag_default::peer_reserve_mib && !tiers_.resident_budget &&
        diag_tier_ram_ < 0) {
        uint64_t unit = 0, bytes = 0;
        for (int l = lo; l < lo + n; ++l) {
            const ExpertLayer& e = pack_.experts[(size_t) l];
            unit += e.blob_bytes;
            bytes += e.total_bytes(g.n_expert);
        }
        bytes += unit;   // one swap spare per layer
        const uint64_t base_reserve = ((uint64_t) tiers_.peer_reserve_mib << 20) + s.peer_prefill_reserve_bytes;
        const uint64_t extra = core::host_vmm_peer_reserve(gpus_.cards[1].device, base_reserve, bytes, unit);
        if (extra) {
            s.peer_prefill_reserve_bytes += extra;
            basalt::log::info(s.area.c_str(), "peer headroom for host VMM: %.1f MiB extra",
                              (double) extra / (1024.0 * 1024.0));
        }
    }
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
    d.peer_group = !tiers_.reproducible && gpus_.mode == program::GpuMode::Peer && gpus_.cards.size() > 1 && cards() == 1;
    d.attn_scratch = attn_batch_scratch_bytes(cache_format_, g.adapter_rank);
    d.n_embd = g.n_embd;
    d.n_used = g.n_used;
    d.n_expert = g.n_expert;
    d.n_ff_exp = g.n_ff_exp;
    d.engram_cols = (int64_t) pack_.engram.hash.n_cols() * 256;
    d.engram_row_bytes = (uint64_t) pack_.engram.hash.n_cols() * pack_.engram.row_bytes;
    bool has_stq = false, need_exl3_dq = false;
    const bool pair1_geom = (g.n_embd % 128 == 0) && (g.n_ff_exp % 128 == 0);
    auto check_t = [&](int t) {
        if (basalt::kernels::cpu::stq_pair_supported(t)) {
            has_stq = true;
            if (!pair1_geom) need_exl3_dq = true;
        } else if (basalt::kernels::cpu::exl3_supported(t) || basalt::kernels::cpu::fitq_supported(t)) {
            has_stq = true;
            need_exl3_dq = true;
        }
    };
    for (const ExpertLayer& e : pack_.experts) {
        d.expert_blob_bytes = std::max<uint64_t>(d.expert_blob_bytes, e.blob_bytes);
        check_t(e.gu_type);
        check_t(e.d_type);
        for (int t : e.expert_gu_type) check_t(t);
        for (int t : e.expert_d_type) check_t(t);
    }
    if (has_stq && adapters() && bank_.experts()) need_exl3_dq = true;
    if (need_exl3_dq) {
        // double-buffered FP16 gate/up [2*n_ff, n_embd] + down [n_embd, n_ff] + 32 MiB cuBLAS room
        d.stq_dq_bytes = 2ull * (3ull * (uint64_t) g.n_embd * (uint64_t) g.n_ff_exp * 2ull) + (32ull << 20);
    } else if (has_stq) {
        // Pure STQ-PAIR1: fused on-the-fly FP16 block-MMA reuses gu_ on larger chunks and needs at most this compact
        // scratch on short chunks (zero FP16 weight dequant buffers, zero cuBLAS workspace).
        d.stq_dq_bytes = (uint64_t) basalt::prefill::stq::scratch_bytes(512, 8, g.n_embd, g.n_ff_exp);
    }
    d.native_experts = pack_.experts.empty() || !std::all_of(pack_.experts.begin(), pack_.experts.end(), layer_is_trellis);
    d.attn_fixed_bytes = attn_batch_fixed_bytes(cache_format_, g.adapter_rank);
    d.attn_token_bytes = attn_batch_token_bytes();
    return d;
}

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
    if (!t || (t->type != 14 && t->type != 13 && t->type != 8 && t->type != 30 && t->type != kernels::cpu::kFitqInt8Row) ||
        t->shape.size() != 2) {
        err = "token_embd.weight is missing or not Q5_K, Q6_K, Q8_0, BF16 or FITQ2 int8row";
        return false;
    }
    const uint64_t n_embd = t->shape[0];
    if (token < 0 || (uint64_t) token >= t->shape[1]) {
        err = "token id out of range";
        return false;
    }
    const bool int8row = t->type == kernels::cpu::kFitqInt8Row;
    const bool q8 = t->type == 8, bf16 = t->type == 30;
    const uint64_t q5_block = 176;
    const uint64_t row_bytes = int8row ? (2u + n_embd) : bf16 ? n_embd * 2 : q8 ? n_embd / 32 * 34 : n_embd / 256 * (t->type == 13 ? q5_block : 210);
    std::vector<uint8_t> row(row_bytes);
    if (!platform::pread_all(embd_fd_, row.data(), row_bytes, t->offset + (uint64_t) token * row_bytes)) {
        err = "cannot read the embedding row";
        return false;
    }
    if (int8row) {
        uint16_t hbits = 0;
        std::memcpy(&hbits, row.data(), 2);
        const float sc = kernels::f32_from_f16(hbits);
        for (uint64_t i = 0; i < n_embd; ++i) out[i] = sc * (float) ((int) row[2 + i] - 128);
    } else if (bf16) {
        for (uint64_t i = 0; i < n_embd; ++i) {
            const uint32_t bits = (uint32_t) (row[2 * i] | (uint32_t) row[2 * i + 1] << 8) << 16;
            std::memcpy(out + i, &bits, 4);
        }
    } else if (q8) {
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
    if (req.ple_row_cache < 0 || req.ple_row_cache > UINT32_MAX)
        return {model::Status::Error, "deepseek41: --ple-row-cache must fit an unsigned 32-bit row count"};
    std::string err;
    if (!open_pack(req.paths.front(), pack_, err)) return {model::Status::Error, "deepseek41: " + err};
    path_ = req.paths.front();
    if (!req.adapters.empty()) {   // read before any weight moves
        if (!bank_.read(places(), req.adapters, err)) return {model::Status::Error, core::refuse_settings("--adapter: " + err)};
        if (bank_.experts() && req.gpus.mode == program::GpuMode::Peer) {
            for (size_t i = 1; i < req.gpus.cards.size(); ++i) {
                int major = 0, minor = 0;
                const int d = req.gpus.cards[i].device;
                if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d) != cudaSuccess ||
                    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, d) != cudaSuccess ||
                    !core::cuda_cc_is_ours(major, minor))
                    return {model::Status::Error,
                            core::refuse_settings("--adapter: the peer card is of an older architecture, which takes no factors for routed experts")};
            }
        }
        pack_.geo.adapter_rank = std::max(1, bank_.max_rank());
    }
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
        const bool fitq = basalt::kernels::cpu::fitq_supported(gu_t) || basalt::kernels::cpu::fitq_supported(d_t);
        const bool exl3 = basalt::kernels::cpu::exl3_supported(gu_t) || basalt::kernels::cpu::stq_pair_supported(gu_t);
        const bool ok_pair = fitq ? basalt::kernels::fitq_expert_supported(gu_t, d_t, g.n_embd, g.n_ff_exp)
                                  : (exl3 ? basalt::kernels::exl3_expert_supported(gu_t, d_t, g.n_embd, g.n_ff_exp)
                                          : basalt::kernels::native_expert_supported(gu_t, d_t, g.n_embd, g.n_ff_exp));
        if (!ok_pair) {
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
    // each section is read from the part that holds it: the tensors of `gguf` from one, the experts from another
    embd_fd_ = platform::open_fd_utf8(pack_.gguf_path);
    experts_fd_ = platform::open_fd_utf8(pack_.experts_range.path);
    if (embd_fd_ < 0 || experts_fd_ < 0) return {model::Status::Error, "deepseek41: cannot open " + (embd_fd_ < 0 ? pack_.gguf_path : pack_.experts_range.path)};
    router_bf16_.clear();
    for (const auto& [name, t] : pack_.tensors) {
        if (t.type == 0 && is_router_weight(name)) {
            bool exact = false;
            if (!f32_range_is_bf16(embd_fd_, t.offset, t.bytes, exact, err))
                return {model::Status::Error, "deepseek41: " + name + ": " + err};
            if (exact) router_bf16_.insert(name);
        }
    }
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
    // gpu-mode split: the layer split cut before any tensor is placed, so every allocation below knows its card
    req_ = &req;
    const bool split_ok = split_open(req.gpus, err);
    req_ = nullptr;   // the request is the caller's: only the hooks above read it, through this pointer
    if (!split_ok) return {model::Status::Error, "deepseek41: " + err};
    if (!load(reads, req.ple_io == "ram", err)) return {model::Status::Error, "deepseek41: " + err};
    for (int c = 0; adapters() != nullptr && c < cards(); ++c) {
        core::OnDevice here(card_device(c));
        const int lo = tier_lo(c), hi = lo + tier_layers(c);
        if (!bank_.upload(err) || !bank_.upload_experts(lo, hi, err) ||
            !bank_.holds(0, g.n_layers, false, err) || !bank_.holds(lo, hi, true, err))
            return {model::Status::Error, "deepseek41: " + err};
    }
    if (adapters() != nullptr && bank_.experts() && req.gpus.mode == program::GpuMode::Peer) {
        for (size_t i = 1; i < req.gpus.cards.size(); ++i) {
            core::OnDevice here(req.gpus.cards[i].device);
            if (!bank_.upload_experts(0, g.n_layers, err) || !bank_.holds(0, g.n_layers, true, err))
                return {model::Status::Error, "deepseek41: " + err};
        }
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
        std::string e;
        if (!core::hold_kv_floor(kv_pool_[(size_t) c], req.kv_floor, kv_floor_shape(c), kv_pool_[(size_t) c].pool.budget(), e, true))
            r = {model::Status::Error, e};
    }
    const auto check_floors = [&] {
        std::vector<core::KvFloorCheck> floors;
        for (int c = 0; c < cards(); ++c) floors.push_back({&kv_pool_[(size_t) c], 0});
        if (std::string e; !core::check_kv_floors(floors, e)) r = {model::Status::Error, e};
        for (int c = 0; r.ok() && req.kv_floor == 0 && c < cards(); ++c) {
            core::OnDevice here(card_device(c));
            const auto why = ctxp::pool_refusal(kv_pool_[(size_t) c].pool.budget(),
                                                kv_floor_shape(c).plan.conv(1), card_device(c));
            if (!why.empty()) r = {model::Status::Error, why};
        }
    };
    // one slot: no slot's buffers come out of the budgets later, so the floors are checked before the tier opens
    if (r.ok() && req.sessions <= 1) check_floors();
    if (r.ok()) r = sessions.front()->prepare();
    for (int i = 1; r.ok() && i < std::max(req.sessions, 1); ++i) {
        std::unique_ptr<model::ModelSession> s = make_session_impl(*this, err);
        if (!s) r = {model::Status::Error, err};
        else sessions.push_back(std::move(s));
    }
    for (int c = 0; r.ok() && c < cards() && sessions.size() > 1; ++c) {   // the slots' buffers out of the pool's budget
        core::KvPool& p = kv_pool_[(size_t) c].pool;
        const uint64_t took = (uint64_t) (sessions.size() - 1) * slot_buffer_bytes(c);
        p.set_budget(p.budget() > took ? p.budget() - took : 0);
    }
    if (r.ok() && sessions.size() > 1) check_floors();
    batch_.set_slots((int) sessions.size());
    planning_ = nullptr;
    return r;
}

model::Result DsModel::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    std::string err;
    for (size_t c = 0; c < shared_tier_.size(); ++c) {   // a tier reserves and backs its slots on the card that runs its layers
        if (!shared_tier_[c].tier) continue;
        core::OnDevice here(card_device((int) c));
        if (!shared_tier_[c].tier->attach(err)) return {model::Status::Error, err};
        if (adapters() != nullptr && bank_.experts()) {
            const int nl = tier_layers((int) c);
            for (int l = 0; l < nl; ++l)
                if (core::PeerExperts* p = shared_tier_[c].tier->peer_for(l); p != nullptr && !p->open_adapters(err))
                    return {model::Status::Error, err};
        }
    }
    if (cards() == 1 && !shared_tier_.empty() && shared_tier_[0].tier)
        warm_cpu_prefill_rates(*this, *shared_tier_[0].tier, card_device(0), tier_lo(0), tier_layers(0));
    // Allocate and pack the optional verify-head strictly after expert-tier attachment so zero
    // expert slots are ever displaced. FITQ_PLAIN8 repacks in place (0 extra weight VRAM); Q6_K allocates a 2-bit proxy.
    const DevTensor* head = tensor("output.weight");
    const bool q6k_head = head && head->ptr && head->type == 14 &&
                          kernels::q6k_vhead_supported((int) pack_.geo.n_embd, pack_.geo.n_vocab, 1);
    const bool plain8_head = head && head->ptr && head->type == kernels::cpu::kFitqPlain8 &&
                             kernels::fitq_plain8_vhead_supported(head->fitq_hdr, (int) pack_.geo.n_embd,
                                                                  pack_.geo.n_vocab, 1);
    const size_t pb = q6k_head ? kernels::q6k_vproxy_bytes((int) pack_.geo.n_embd, pack_.geo.n_vocab) : 0;
    const size_t wsb = q6k_head ? kernels::q6k_vhead_scratch_bytes()
                                : (plain8_head ? kernels::fitq_plain8_vhead_scratch_bytes() : 0);
    const bool explicit_cap = tiers_.expert_cache > 0 || diag_tier_vram_ >= 0;
    const auto can_fit_vhead = [&](int card, uint64_t need_bytes, bool in_place) -> bool {
        if ((!q6k_head && !plain8_head) || card < 0 || card >= cards()) return false;
        core::OnDevice here(card_device(card));
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (!core::device_memory(-1, free_b, total_b, why)) return false;
        const core::ExpertTier* t = shared_tier_[(size_t) card].tier.get();
        const int64_t total_exp = (int64_t) tier_n_[(size_t) card] * (int64_t) pack_.geo.n_expert;
        const core::ExpertTier::Reserve tr = tier_reserve(card);
        const core::SharedKvPool& kvp = kv_pool_[(size_t) card];
        const uint64_t kv_credit = core::policy::kv_floor_credit(
            kvp.reservoir.floor_bytes(), kvp.floor_one_conv, tr.caches, tr.copies, tr.modules);
        VheadProxyBudget b;
        b.has_q6k_head = true;
        b.in_place = in_place;
        b.explicit_tier_cap = explicit_cap;
        b.all_experts_on_gpu = (t == nullptr) || (t->gpu_slots() >= total_exp);
        b.free_bytes = free_b;
        b.free_floor = t ? t->free_floor() : ((uint64_t) tiers_.vram_reserve_mib << 20);
        // Preserve remaining KV growth room and kernel-module room beside free_floor.
        b.headroom_bytes = tr.copies > kv_credit ? tr.copies - kv_credit : 0;
        b.proxy_bytes = need_bytes;
        return vhead_proxy_fits(b);
    };
    if (plain8_head) {
        const size_t act_b = session_vhead_bytes((int) pack_.geo.n_embd);
        const uint64_t need = (uint64_t) wsb + (uint64_t) sessions.size() * (uint64_t) act_b;
        if (can_fit_vhead(head_card(), need, /*in_place=*/true)) {
            core::OnDevice here(head->device);
            if (cudaMalloc(&vhead_ws_, wsb) == cudaSuccess && cudaMemset(vhead_ws_, 0, wsb) == cudaSuccess) {
                kernels::fitq_plain8_vpack(head->ptr, head->fitq_hdr, (int) pack_.geo.n_embd, pack_.geo.n_vocab,
                                           nullptr);
                if (cudaDeviceSynchronize() == cudaSuccess) {
                    vhead_plain8_ = true;
                    basalt::log::info("basalt deepseek41",
                                      "fitq_plain8_vhead: in-place hi3+lo5 on GPU %d (0 MiB proxy)", head->device);
                    for (auto& s : sessions)
                        if (s) attach_session_vhead(*s);
                } else {
                    cudaFree(vhead_ws_);
                    vhead_ws_ = nullptr;
                    cudaGetLastError();
                }
            } else {
                if (vhead_ws_) {
                    cudaFree(vhead_ws_);
                    vhead_ws_ = nullptr;
                }
                cudaGetLastError();
            }
        }
    } else if (q6k_head) {
        const size_t q8b = session_vhead_bytes((int) pack_.geo.n_embd);
        const uint64_t need = (uint64_t) pb + (uint64_t) wsb + (uint64_t) sessions.size() * (uint64_t) q8b;
        if (can_fit_vhead(head_card(), need, /*in_place=*/false)) {
            core::OnDevice here(head->device);
            if (cudaMalloc(&vhead_proxy_, pb) == cudaSuccess && cudaMalloc(&vhead_ws_, wsb) == cudaSuccess &&
                cudaMemset(vhead_ws_, 0, wsb) == cudaSuccess) {
                kernels::q6k_vproxy_pack(head->ptr, (int) pack_.geo.n_embd, pack_.geo.n_vocab, vhead_proxy_, nullptr);
                if (cudaDeviceSynchronize() == cudaSuccess) {
                    basalt::log::info("basalt deepseek41", "q6k_vhead proxy: %.0f MiB on GPU %d",
                                      (double) pb / (1024.0 * 1024.0), head->device);
                    for (auto& s : sessions)
                        if (s) attach_session_vhead(*s);
                } else {
                    cudaFree(vhead_ws_);
                    cudaFree(vhead_proxy_);
                    vhead_ws_ = nullptr;
                    vhead_proxy_ = nullptr;
                    cudaGetLastError();
                }
            } else {
                if (vhead_ws_) {
                    cudaFree(vhead_ws_);
                    vhead_ws_ = nullptr;
                }
                if (vhead_proxy_) {
                    cudaFree(vhead_proxy_);
                    vhead_proxy_ = nullptr;
                }
                cudaGetLastError();
            }
        }
    }
    if (std::shared_ptr<DsparkDrafter> d = shared_drafter_.lock()) {
        const bool allow_owned =
            drafter_card_ != head_card() &&
            can_fit_vhead(drafter_card_, (uint64_t) pb + (uint64_t) wsb, plain8_head);
        d->attach_vhead_proxy(allow_owned);
    }
    return {};
}

model::PeerHooks* DsModel::peer() const { return cut_ > 0 ? nullptr : shared_tier_[0].tier.get(); }

}  // namespace basalt::models::deepseek41
