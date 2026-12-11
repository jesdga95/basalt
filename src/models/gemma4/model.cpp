// src/models/gemma4/model.cpp - loads a Gemma 4 pack: dense weights to their layer's card, the embedding to mapped host
// memory, and routed experts to their layer's card in split mode or core::ExpertTier on one card.
#include "models/gemma4/model.hpp"

#include "models/gemma4/experts.hpp"
#include "models/gemma4/prompt.hpp"

#include "basalt/models/vram_reserve.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/card_link.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/mapped_table.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/program/gpu_select.hpp"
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
constexpr int kTypeMxfp8 = 46;
constexpr int kTypeF8 = 44;
constexpr int kTypeNvfp4Planes = 45;
// what each session needs beside its caches (its graphs and staging), and what the card keeps free for the kernels'
// modules and the driver
constexpr uint64_t kSessionFixed = 96 * kMiB;
constexpr uint64_t kCardSpare = (uint64_t) models::kGemma4Reserve.mib * kMiB;
// a slot's drafter keeps its chain buffers and its per-draft-count graphs beside the pool (an admission estimate: the
// pool's budget itself is measured from the memory left after the sessions are made)
constexpr uint64_t kDrafterOwn = 8 * kMiB;

uint64_t layer_cache_bytes(const Geometry& g, int l, int64_t context, KvType kv) {
    const LayerShape s = g.shape(l);
    const uint64_t cell = (uint64_t) s.n_kv * s.hd * kv_elem_bytes(kv) * (s.one ? 1 : 2);
    return cell * (s.window > 0 ? (uint64_t) s.window + kChunk : (uint64_t) context);
}

}  // namespace

uint64_t session_bytes(const Geometry& g, int64_t context, KvType kv) {
    uint64_t caches = 0;
    for (int l = 0; l < g.n_layers; ++l) caches += layer_cache_bytes(g, l, context, kv);
    return caches + kSessionFixed + (uint64_t) kRows * (uint64_t) g.n_vocab * 4;
}

void mlp_workspace(const Geometry& g, int64_t n_ff_pad, bool mlp_nvfp4, int rows, size_t& partial, size_t& tickets) {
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
        const size_t groups = (size_t) (rows + kRows - 1) / kRows;
        partial = std::max(partial, groups * p);
        tickets = std::max(tickets, groups * t);
    }
}

uint64_t shared_bytes(const Geometry& g, int64_t n_ff_pad, bool mlp_nvfp4, int64_t context, KvType kv, bool mxfp8, bool pooled,
                      bool beside, bool head, int sessions) {
    const uint64_t E = (uint64_t) g.n_embd;
    const uint64_t qmax = (uint64_t) g.n_head * std::max(g.hd_swa, g.hd_full);
    const auto rowbuf = [&](uint64_t R) { return R * (4 * E + 3 * qmax + 3 * (uint64_t) n_ff_pad) * 4; };
    const auto experts = [&](uint64_t R) { return g.moe() ? R * (uint64_t) g.n_used * (E * 4 + (uint64_t) g.n_ff_exp * 16) + (64ull << 20) : 0; };
    const uint64_t attn = attn_scratch_floats(kRows, g.n_head, std::max(g.hd_swa, g.hd_full)) * 4;   // (in groups of kRows rows)
    // batch windows of the sessions' rows (window_rows: up to kBatchRows, a pack with experts without the KV pool kRows);
    // one session runs no batch window. `beside`: the single-card KV-pool path's decode-window scratch for a short prompt
    // piece read beside the windows. `head`: this card writes the batch logits (one card, or a split's first).
    const bool wide = pooled || !g.moe();
    const int R = window_rows(sessions, wide);
    size_t ws_p = 0, ws_t = 0, side_p = 0, side_t = 0;
    mlp_workspace(g, n_ff_pad, mlp_nvfp4, R, ws_p, ws_t);
    const bool windows = sessions > 1;
    if (beside && wide && windows) mlp_workspace(g, n_ff_pad, mlp_nvfp4, kRows, side_p, side_t);
    const uint64_t act = packed_act_bytes(R, std::max({(int64_t) E, (int64_t) qmax, n_ff_pad}));
    const uint64_t side = beside && wide && windows ? rowbuf(kRows) + experts(kRows) + attn + packed_act_bytes(kRows, std::max({(int64_t) E, (int64_t) qmax, n_ff_pad})) + (side_p + side_t) * 4 : 0;
    return rowbuf(R) + experts(R) + attn + act + side + (ws_p + ws_t) * 4 + (windows && head ? (uint64_t) R * (uint64_t) g.n_vocab * 4 : 0) + 256 * kMiB +
           PromptPath::bytes(g, n_ff_pad, mlp_nvfp4, context, kv, mxfp8);
}

Gemma4Model::Gemma4Model() = default;

model::SplitSpec Gemma4Model::split_spec(const model::GpuCards& cards) const {
    model::SplitSpec s;
    const Geometry& g = pack_.geo;
    const int64_t want = planning_->max_context > 0 ? planning_->max_context : kDefaultContext;
    // one --vram-reserve-mib rule for every path: a value given is kept (0 included), unset takes kCardSpare
    const uint64_t reserve = (uint64_t) program::resolve_vram_reserve(planning_->vram_reserve_given, planning_->vram_reserve_mib,
                                                                     (int) (kCardSpare / kMiB), 0).mib * kMiB;
    // a split's two cards: each has its own scratch, and only the first (the head) holds the batch logits
    const bool split_pooled = planning_->kv_pool;
    const int split_sessions = std::max(planning_->sessions, 1);
    const uint64_t scratch0 = shared_bytes(g, n_ff_pad_, mlp_nvfp4_, want, kv_, mxfp8_experts_, split_pooled, false, true, split_sessions);
    const uint64_t scratch1 = shared_bytes(g, n_ff_pad_, mlp_nvfp4_, want, kv_, mxfp8_experts_, split_pooled, false, false, split_sessions);
    s.layer.resize((size_t) g.n_layers);
    for (int l = 0; l < g.n_layers; ++l) {
        uint64_t bytes = layer_cache_bytes(g, l, want, kv_);
        const std::string prefix = "blk." + std::to_string(l) + ".";
        auto it = pack_.tensors.lower_bound(prefix);
        while (it != pack_.tensors.end() && it->first.rfind(prefix, 0) == 0) {
            bytes += it->second.bytes;
            ++it;
        }
        // each MoE layer's routed experts live on the card that runs the layer; count their VRAM so the cut
        // sees the real GPU memory per card and the balances across cards match the expert spread
        if ((size_t) l < pack_.experts.size())
            bytes += (uint64_t) g.n_expert * ((pack_.experts[(size_t) l].blob_bytes + 255) / 256 * 256);
        s.layer[(size_t) l] = bytes;
    }
    uint64_t head = 0, tail = 0;
    for (const auto& [name, tensor] : pack_.tensors)
        if (name == "output_norm.weight") tail += tensor.bytes;
        else if (name.rfind("assistant.", 0) == 0) {
            if (planning_->spec >= 2) tail += tensor.bytes;
        }
        else if (name.rfind("blk.", 0) != 0 && name != "token_embd.weight" && name.rfind("assistant.", 0) != 0)
            head += tensor.bytes;
    const TensorRef* embd = pack_.find("token_embd.weight");
    const uint64_t on_card = embd_vram_ && embd ? embd->bytes : 0;
    const bool second_reads = planning_->spec >= 2 && g.drafter.present;
    s.fixed = {scratch0 + kSessionFixed + (uint64_t) kRows * g.n_vocab * 4 + head + reserve + on_card,
               scratch1 + kSessionFixed + tail + reserve + (second_reads ? on_card : 0)};
    for (const auto& card : cards.cards) s.room.push_back(core::card_free_bytes(card.device));
    if (g.moe() && !cards.diag_same && !model::split_cut(cards, s).error.empty()) {
        // Try again with only the homes a tier needs to start. Its staging of the other experts in two layers is
        // charged to both cards. A cut that fits every expert keeps its original placement and decode speed.
        uint64_t largest_slot = 0;
        for (size_t l = 0; l < pack_.experts.size(); ++l) {
            const uint64_t slot = (pack_.experts[l].blob_bytes + 255) / 256 * 256;
            largest_slot = std::max(largest_slot, slot);
            s.layer[l] -= (uint64_t) (g.n_expert - 1) * slot;
        }
        const uint64_t staging = 2 * (uint64_t) (g.n_expert - 1) * largest_slot;
        for (uint64_t& fixed : s.fixed) fixed += staging;
    }
    return s;
}

bool Gemma4Model::split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string& err) {
    if (cut.first.size() != 2 || cut.first[1] <= 0 || cut.first[1] >= pack_.geo.n_layers || devices.size() != 2) {
        err = "the layer split needs two nonempty parts";
        return false;
    }
    cut_ = cut.first[1];
    second_ = devices[1];
    tier_lo_[0] = 0;
    tier_n_[0] = cut_;
    tier_lo_[1] = cut_;
    tier_n_[1] = pack_.geo.n_layers - cut_;
    return true;
}

std::string Gemma4Model::split_part(size_t card) const {
    return card == 0 ? "head and logits" : "last layers";
}

uint64_t Gemma4Model::slot_own_bytes(int card) const {
    const Geometry& g = pack_.geo;
    uint64_t n = 0;
    if (!split() || card == 0)   // the head card's draw, log-probability and bias/mask buffers
        n += (uint64_t) 4 * 32 * 4 +
             (basalt::kernels::row_logprobs_scratch_floats(kRows, g.n_vocab) + (uint64_t) kRows * basalt::kernels::kLogprobStride) * 4 +
             2 * (uint64_t) g.n_vocab * 4;
    if (drafter() && (split() ? card == 1 : card == 0)) n += kDrafterOwn;
    return n;
}

// Whether every card's pool would still hold one conversation of the whole context with one more slot made.
bool Gemma4Model::slot_room() const {
    for (int card = 0; card < (split() ? 2 : 1); ++card) {
        const uint64_t full = least_[(size_t) card] + position_bytes(card) * (uint64_t) ctx_ + rings_bytes(card) + slot_own_bytes(card);
        if (pool_room(card) < full) return false;
    }
    return true;
}

// The bytes of one expert in every layer `card`'s tier covers (a split card's slice, one card: every layer): the tier
// sizes its homes from the same slice, so the planner's estimate and the tier agree.
ExpertRoom Gemma4Model::expert_room(int card) const {
    ExpertRoom r;
    const int lo = tier_lo_[(size_t) card];
    const int hi = std::min(lo + tier_n_[(size_t) card], (int) pack_.experts.size());
    for (int l = lo; l < hi; ++l) {
        const ExpertLayer& el = pack_.experts[(size_t) l];
        const uint64_t slot = (el.blob_bytes + 255) / 256 * 256;   // the tier's slots are 256-byte aligned
        r.one_each += slot;
        r.slot = std::max(r.slot, slot);
    }
    return r;
}

// `card`'s routed experts: the MoE layers it covers (one card: every layer; a split: its layer slice), its own device
// in a split, and the CPU pool the two split tiers share.
core::ExpertTierSpec Gemma4Model::tier_spec(int card, const model::LoadRequest& req) const {
    const Geometry& g = pack_.geo;
    const int lo = tier_lo_[(size_t) card], n = tier_n_[(size_t) card];
    core::ExpertTierSpec s;
    s.area = "basalt gemma4";
    s.name = "gemma4";
    s.n_layers = n;
    s.n_expert = g.n_expert;
    s.top_k = g.n_used;
    s.n_embd = g.n_embd;
    s.n_ff = g.n_ff_exp;
    for (int l = lo; l < lo + n; ++l) {
        const ExpertLayer& el = pack_.experts[(size_t) l];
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
    if (!split()) {
        s.gpus = req.gpus;
        s.pool_workers = req.pool_workers;
    } else {   // the card of a split runs its own tier alone: its homes on its own device
        s.gpus.mode = program::GpuMode::One;
        s.gpus.cards.push_back({});
        s.gpus.cards.back().device = card_device(card);
        // one CPU worker budget for the split: the machine's full count in ONE pool both tiers join
        const kernels::cpu::PoolAffinity aff =
            req.pool_affinity_given ? req.pool_affinity : kernels::cpu::PoolAffinity::All;
        if (!split_pool_)
            split_pool_ = std::make_shared<kernels::cpu::ExpertPool>(
                kernels::cpu::start_pool_workers(req.pool_workers, req.pool_affinity_given, aff), aff);
        s.shared_pool = split_pool_;
        // the profile ranks the model's MoE layers; a card's tier holds a slice of them and takes its slice
        s.profile_layers = g.n_layers;
        s.profile_layer_lo = lo;
    }
    s.diag_tier_ram = req.diag_tier_ram;
    s.diag_tier_vram = req.diag_tier_vram;
    s.diag_tier_frozen = req.diag_tier_frozen;
    s.vram_reserve_mib = 0;   // the card's spare is in `need`
    s.peer_reserve_mib = req.peer_reserve_mib;
    s.expert_cache = req.expert_cache;
    s.resident_budget = req.resident_budget;
    s.pool_affinity = req.pool_affinity;
    s.pool_affinity_given = req.pool_affinity_given;
    s.expert_profile = req.expert_profile;
    s.keep_homes = true;   // a prompt stages the RAM experts beside the homes, it borrows no slot
    return s;
}

// The homes a layer, h, leave the room of a prompt's staging of the other n_expert - h experts in two layers' buffers:
// h one_each + 2 (n_expert - h) slot <= what the context leaves. The tier sizes its homes from the same room, so it holds
// at least h a layer and the staging fits once its copies beside the homes give way (shrink).
bool Gemma4Model::open_tier(const model::LoadRequest& req, int card, uint64_t need, uint64_t free_b,
                            core::LoadPlan& reads, std::string& err) {
    const Geometry& g = pack_.geo;
    const ExpertRoom room = expert_room(card);
    const uint64_t left = free_b > need ? free_b - need : 0;
    // the homes h a layer that leave the room of a prompt's staging of the other n_expert - h experts in two layers'
    // buffers: h one_each + 2 (n_expert - h) slot <= what the card has left. Search rather than divide, since a card
    // with few layers can have one_each <= 2 slot
    int64_t h = 0;
    for (int64_t cand = g.n_expert; cand >= 1; --cand)
        if ((uint64_t) cand * room.one_each + 2 * (uint64_t) (g.n_expert - cand) * room.slot <= left) {
            h = cand;
            break;
        }
    // an exact --expert-cache or the diagnostic's homes cap them as the tier does (the tier's own layer count, so a
    // split card's slice uses the same cap_per_layer the tier will)
    if (req.expert_cache > 0) h = std::min<int64_t>(h, req.expert_cache / std::max(tier_n_[(size_t) card], 1));
    if (req.diag_tier_vram >= 0) h = std::min<int64_t>(h, req.diag_tier_vram);
    stage_experts_[(size_t) card] = (int) (g.n_expert - h);
    stage_slot_[(size_t) card] = room.slot;
    core::ExpertTierSpec s = tier_spec(card, req);
    if (cudaHostAlloc((void**) &tier_rows_[(size_t) card], (size_t) kMoePairs * g.n_embd * sizeof(float),
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        tier_rows_[(size_t) card] = nullptr;
        err = "cannot pin the experts' host rows";
        return false;
    }
    tier_[(size_t) card] = std::make_shared<core::ExpertTier>(std::move(s));
    core::ExpertTier::Reserve res;
    res.copies = res.homes = need + 2 * (uint64_t) stage_experts_[(size_t) card] * room.slot;
    res.beside_homes = need;
    return tier_[(size_t) card]->open(res, tier_rows_[(size_t) card], reads, err);
}

Gemma4Model::~Gemma4Model() {
    for (auto& e : experts_) e.reset();   // their threads first, then the tiers they read
    for (auto& t : tier_) t.reset();
    for (int card = 0; card < (split() ? 2 : 1); ++card)
        if (clear_stream_[(size_t) card]) {
            core::OnDevice here(card_device(card));
            cudaStreamDestroy(clear_stream_[(size_t) card]);
        }
    if (cut_stage_) cudaFreeHost(cut_stage_);
    if (prompt_stage_) cudaFreeHost(prompt_stage_);
    for (float* p : tier_rows_)
        if (p) cudaFreeHost(p);
    for (auto [device, p] : dev_) {
        core::OnDevice here(device);
        cudaFree(p);
    }
    if (embd_host_) cudaFreeHost(embd_host_);
    if (fd_ >= 0) platform::close_fd(fd_);
}

void* Gemma4Model::device_buf(uint64_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
    dev_.push_back({weight_device_, p});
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
    it.device = weight_device_;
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
    it.device = weight_device_;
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
    weight_device_ = device_;
    kv_ = req.kv == "fp8" ? KvType::F8 : KvType::F16;
    const Geometry& g = pack_.geo;
    const TensorRef* embedding = pack_.find("token_embd.weight");
    if (!embedding || embedding->type != kTypeBF16 || embedding->bytes != (uint64_t) g.n_vocab * g.n_embd * 2)
        return {model::Status::Error, "gemma4: token_embd.weight is not BF16 [n_embd][n_vocab]"};
    const TensorRef* first_down = pack_.find("blk.0.ffn_down.weight");
    if (!first_down || first_down->shape.size() != 2)
        return {model::Status::Error, "gemma4: blk.0.ffn_down.weight is missing"};
    n_ff_pad_ = (int64_t) first_down->shape[0];
    mlp_nvfp4_ = first_down->type == kTypeNvfp4Planes;
    if (n_ff_pad_ < g.n_ff || n_ff_pad_ % 128)
        return {model::Status::Error, "gemma4: the MLP's padded width is not a multiple of 128 at least its width"};
    if (mlp_nvfp4_ && (n_ff_pad_ % 256 || g.n_embd % 256))
        return {model::Status::Error, "gemma4: an NVFP4 MLP whose widths are not multiples of 256"};
    for (const ExpertLayer& el : pack_.experts) mxfp8_experts_ = mxfp8_experts_ || el.gu_type == kTypeMxfp8;
    if (req.gpus.mode == program::GpuMode::Split) {
        // The cut must price a VRAM fallback before it chooses the two cards' layers.
        if (cudaHostAlloc((void**) &embd_host_, embedding->bytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess) {
            if (cudaHostGetDevicePointer((void**) &embd_dev_, embd_host_, 0) != cudaSuccess)
                return {model::Status::Error, "gemma4: cannot map the split's token embedding"};
        } else {
            cudaGetLastError();
            embd_vram_ = true;
        }
        planning_ = &req;
        const bool ok = split_open(req.gpus, err);
        planning_ = nullptr;
        if (!ok) return {model::Status::Error, "gemma4: " + err};
    }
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
        const TensorRef* t = embedding;
        core::LoadItem it;
        it.file = file;
        it.off = t->offset;
        it.bytes = t->bytes;
        if (split()) {
            if (embd_vram_) {
                embd_dev_ = (uint16_t*) device_buf(t->bytes);
                if (!embd_dev_) return fail("cannot place the split's token embedding on the main card");
                it.dev = embd_dev_;
                it.device = device_;
                if (g.drafter.present && req.spec >= 2) {
                    if (card_device(1) == device_) {
                        embd_second_ = embd_dev_;   // --diag-gpu-same: both parts run on the same card
                    } else {
                        weight_device_ = card_device(1);
                        {
                            core::OnDevice here(weight_device_);
                            embd_second_ = (uint16_t*) device_buf(t->bytes);
                        }
                        weight_device_ = device_;
                        if (!embd_second_) return fail("cannot place the split's token embedding on the drafter's card");
                        core::LoadItem copy = it;
                        copy.from = (const uint8_t*) embd_dev_;
                        copy.from_device = device_;
                        copy.dev = embd_second_;
                        copy.device = card_device(1);
                        copy.count = 0;   // one file read, copied after it lands on the first card
                        reads.add(copy);
                    }
                }
                basalt::log::warn("basalt gemma4", "cannot pin %llu MiB for the token embedding, kept in VRAM on %s",
                                  (unsigned long long) (t->bytes >> 20), embd_second_ && embd_second_ != embd_dev_ ? "both cards" : "the main card");
            } else {
                if (g.drafter.present && req.spec >= 2) {
                    core::OnDevice here(card_device(1));
                    if (cudaHostGetDevicePointer((void**) &embd_second_, embd_host_, 0) != cudaSuccess)
                        return fail("cannot map the token embedding on the second card");
                }
                it.host = reinterpret_cast<uint8_t*>(embd_host_);
            }
        } else {
            core::MappedTable embd;
            if (!core::alloc_mapped_or_vram(t->bytes, it, "basalt gemma4", "the token embedding",
                                            [&](uint64_t b) { return device_buf(b); }, embd, err))
                return fail(err);
            embd_host_ = static_cast<uint16_t*>(embd.host);
            embd_dev_ = static_cast<uint16_t*>(embd.dev);
        }
        reads.add(it);
    }
    if (!mat("output", V, E, reads, file, head_, err, true)) return fail(err);
    {
        weight_device_ = card_device(split() ? 1 : 0);
        core::OnDevice here(weight_device_);
        output_norm_ = small("output_norm.weight", (uint64_t) E, reads, file, err);
    }
    weight_device_ = device_;
    if (!output_norm_) return fail(err);
    {   // the router input's unweighted norm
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
    // the rotary tables of the two layer kinds, for the longest context the model takes
    const int64_t want = req.max_context > 0 ? req.max_context : kDefaultContext;
    for (int card = 0; card < (split() ? 2 : 1); ++card) {
        weight_device_ = card_device(card);
        core::OnDevice here(weight_device_);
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
            (kind == 0 ? rope_swa_[card] : rope_full_[card]) = {dl, dh};
        }
    }
    weight_device_ = device_;
    layers_.assign((size_t) g.n_layers, LayerWeights{});
    layer_bytes_.clear();
    // the experts load through each card's tier (tier_spec/open_tier), not as per-layer blobs here
    if (split()) {
        cut_norm_ = small("blk." + std::to_string(cut_) + ".attn_norm.weight", (uint64_t) E, reads, file, err);
        if (!cut_norm_) return fail(err);
    }
    for (int l = 0; l < g.n_layers; ++l) {
        weight_device_ = card_device(card_of(l));
        core::OnDevice here(weight_device_);
        LayerWeights& w = layers_[(size_t) l];
        const std::string b = "blk." + std::to_string(l) + ".";
        w.sh = g.shape(l);
        w.rope = w.sh.window > 0 ? rope_swa_[card_of(l)] : rope_full_[card_of(l)];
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
    weight_device_ = device_;

    // the assistant drafter, when the pack has one and the verify window drafts
    if (req.spec >= 2 && g.drafter.present) {
        weight_device_ = card_device(split() ? 1 : 0);
        core::OnDevice here(weight_device_);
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
            w.rope = sw ? rope_swa_[split() ? 1 : 0] : rope_full_[split() ? 1 : 0];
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
        weight_device_ = device_;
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
    if (split()) {
        ctx_ = want;
        pooled_ = req.kv_pool;
        const program::VramReserve split_reserve = program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib,
                                                                               (int) (kCardSpare / kMiB), 0);
        program::log_vram_reserve("basalt gemma4", split_reserve);
        const uint64_t reserve = (uint64_t) split_reserve.mib * kMiB;
        card_spare_ = reserve > vision_modules ? reserve - vision_modules : 0;
        pool_spare_ = {reserve + vision_room, reserve};
        const uint64_t scratch0 = shared_bytes(g, n_ff_pad_, mlp_nvfp4_, want, kv_, mxfp8_experts_, req.kv_pool, false, true, req.sessions);
        const uint64_t scratch1 = shared_bytes(g, n_ff_pad_, mlp_nvfp4_, want, kv_, mxfp8_experts_, req.kv_pool, false, false, req.sessions);
        for (int card = 0; card < 2; ++card) {
            core::OnDevice here(card_device(card));
            size_t free_b = 0, total_b = 0;
            basalt::core::gpu_mem_info(&free_b, &total_b);
            uint64_t need = (card == 0 ? scratch0 : scratch1) + kSessionFixed + reserve;
            if (card == 0) need += vision_room;
            if (card == 0) need += (uint64_t) kRows * g.n_vocab * 4;                    // the output head's logits
            if (card == 1 && drafter()) need += (uint64_t) kRows * g.n_embd * 4;         // the assistant drafter's tap
            for (int l = 0; l < g.n_layers; ++l)
                if (card_of(l) == card) need += layer_cache_bytes(g, l, want, kv_);
            if (free_b < need)
                return fail("gpu-mode split: card " + std::to_string(card) + " needs " + std::to_string(need >> 20) +
                            " MiB for its caches and scratch after the weights, " + std::to_string(free_b >> 20) +
                            " MiB are free (lower --max-context or use --kv fp8)");
            // the card's routed experts: its homes beside what its layers and the context need, the rest in RAM
            if (g.moe() && !open_tier(req, card, need, free_b, reads, err)) return fail(err);
        }
        int experts_ram = 0;
        if (g.moe())
            for (int card = 0; card < 2; ++card) experts_ram += stage_experts_[(size_t) card];
        basalt::log::info("basalt gemma4", "weights: layer split at %d of %d%s; context %lld, %s KV", cut_, g.n_layers,
                          g.moe() ? (experts_ram == 0 ? ", every expert on its layer's card" : ", experts in the cards' tiers") : "",
                          (long long) ctx_, kv_ == KvType::F8 ? "fp8" : "fp16");
        return {};
    }
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    const program::VramReserve reserve = program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kGemma4Reserve.mib, 0);
    program::log_vram_reserve("basalt gemma4", reserve);
    const uint64_t asked = (uint64_t) reserve.mib * kMiB;
    card_spare_ = asked > vision_modules ? asked - vision_modules : 0;   // [vision]
    const uint64_t spare = card_spare_ + vision_room;
    const uint64_t n_sess = (uint64_t) std::max(req.sessions, 1);
    // the experts' least: top-k slots in every layer and a prompt's staging of every expert (two layers' worth). one
    // card: the tier covers every layer, so the estimate is the whole model's
    tier_lo_[0] = 0;
    tier_n_[0] = g.n_layers;
    const ExpertRoom room = expert_room(0);
    const uint64_t least = g.moe() ? (uint64_t) g.n_used * room.one_each + 2 * (uint64_t) g.n_expert * room.slot : 0;
    // with the KV pool a session costs nothing idle: the pool holds one of the whole context (the experts' tier takes what
    // that leaves)
    pooled_ = req.kv_pool;
    pool_spare_[0] = spare;
    // (slots past the first are made in attach while the card has room for them)
    const uint64_t need = pooled_ ? shared_bytes(g, n_ff_pad_, mlp_nvfp4_, want, kv_, mxfp8_experts_, pooled_, pooled_, true, (int) n_sess) + spare + slot_own_bytes(0) +
                                        (session_bytes(g, want, kv_) - kSessionFixed)
                                  : session_bytes(g, want, kv_) * n_sess + shared_bytes(g, n_ff_pad_, mlp_nvfp4_, want, kv_, mxfp8_experts_, pooled_, pooled_, true, (int) n_sess) + spare;
    if (pooled_ && need > free_b)
        return fail("--max-context " + std::to_string(want) + " needs " + std::to_string(need >> 20) + " MiB beside the weights for one " +
                    "conversation of the whole context, " + std::to_string(free_b >> 20) + " MiB are free (a smaller --max-context or --kv fp8)");
    if (!pooled_ && need + least > free_b) {
        const uint64_t per = (session_bytes(g, 2, kv_) - session_bytes(g, 1, kv_)) * n_sess +
                             shared_bytes(g, n_ff_pad_, mlp_nvfp4_, 2, kv_, mxfp8_experts_, pooled_, pooled_, true, (int) n_sess) -
                             shared_bytes(g, n_ff_pad_, mlp_nvfp4_, 1, kv_, mxfp8_experts_, pooled_, pooled_, true, (int) n_sess);
        const uint64_t base = session_bytes(g, 0, kv_) * n_sess + shared_bytes(g, n_ff_pad_, mlp_nvfp4_, 0, kv_, mxfp8_experts_, pooled_, pooled_, true, (int) n_sess) + spare + least;
        const int64_t fits = free_b > base ? (int64_t) ((free_b - base) / per) : 0;
        return fail("--max-context " + std::to_string(want) + " needs " + std::to_string((need + least) >> 20) +
                    " MiB beside the weights, " + std::to_string(free_b >> 20) + " MiB are free: at most about " + std::to_string(fits) +
                    " positions fit (a smaller --max-context, --kv fp8 or a lower --max-running)");
    }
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
                      (long long) ctx_, (unsigned long long) n_sess, kv_ == KvType::F8 ? "fp8" : "fp16");
    return {};
}

model::Result Gemma4Model::attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    {
        std::string err;
        for (int card = 0; card < (split() ? 2 : 1); ++card) {
            core::ExpertTier* t = tier(card);
            if (!t) continue;
            core::OnDevice here(card_device(card));   // the tier's RAM tier, slots and tables belong to this card
            if (!t->attach(err) || !(experts_[(size_t) card] = TierExperts::make(*this, *t, card, tier_rows_[(size_t) card], err)))
                return {model::Status::Error, "gemma4: " + err};
        }
    }
    if (split()) {
        // one pinned hand-off buffer and one prompt-chunk buffer for the whole model: every session shares them, since one
        // window or chunk crosses the cut at a time
        const int64_t E = pack_.geo.n_embd;
        const uint64_t rows = (uint64_t) window_rows();
        const size_t cut = (size_t) rows * (size_t) E * 4 + packed_act_bytes((int) rows, E) + (size_t) 2 * rows * 4;
        const size_t prompt = (size_t) kChunk * (size_t) E * 4;
        cut_stage_ = nullptr;
        if (cudaMallocHost(&cut_stage_, cut) != cudaSuccess) {
            cudaGetLastError();
            cut_stage_ = nullptr;
            return {model::Status::Error, "gemma4: cannot allocate the split's host staging"};
        }
        prompt_stage_ = nullptr;
        if (cudaMallocHost(&prompt_stage_, prompt) != cudaSuccess) {
            cudaGetLastError();
            prompt_stage_ = nullptr;
            cudaFreeHost(cut_stage_);
            cut_stage_ = nullptr;
            return {model::Status::Error, "gemma4: cannot allocate the split's host staging"};
        }
    }
    if (pooled_) {
        for (int card = 0; card < (split() ? 2 : 1); ++card) {
            core::OnDevice here(card_device(card));
            int lo = 0, hi = 0;
            cudaDeviceGetStreamPriorityRange(&lo, &hi);
            if (cudaStreamCreateWithPriority(&clear_stream_[(size_t) card], cudaStreamNonBlocking, hi) != cudaSuccess)
                return {model::Status::Error, "gemma4: cannot create a pool stream"};
        }
    }
    for (int i = 0; i < std::max(req.sessions, 1); ++i) {
        // with the KV pool a slot costs only its own small buffers idle: slots past the first are made while the pool keeps
        // one conversation of the whole context (running slots share it; a long conversation preempts the newest)
        if (i > 0 && pooled_ && !slot_room()) {
            basalt::log::info("basalt gemma4", "%d slots of %d: the next would leave a KV pool short of one conversation of the "
                              "whole context", i, req.sessions);
            break;
        }
        std::string err;
        auto s = make_session(*this, err);
        if (!s) {
            // slots past the first are optional: a session that does not fit lowers the count instead of failing the start
            if (i == 0) return {model::Status::Error, "gemma4: " + err};
            basalt::log::info("basalt gemma4", "%d slots of %d: the next could not be made (%s)", i, req.sessions, err.c_str());
            break;
        }
        sessions.push_back(std::move(s));
    }
    for (auto& s : sessions)
        if (model::Result r = s->prepare(); !r.ok()) return r;
    if (pooled_) {
        for (int card = 0; card < (split() ? 2 : 1); ++card) {
            const uint64_t budget = pool_room(card);
            const uint64_t full = least_[(size_t) card] + position_bytes(card) * (uint64_t) ctx_ + rings_bytes(card);
            if (budget < full)
                return {model::Status::Error, "gemma4: card " + std::to_string(card) + " KV pool has " +
                                                  std::to_string(budget >> 20) + " MiB, one full conversation needs " +
                                                  std::to_string(full >> 20) + " MiB; lower --max-context"};
            kv_pool_[(size_t) card].pool.set_budget(budget);
            basalt::log::info("basalt gemma4", "card %d KV pool: %.2f GiB, one full conversation %.2f GiB", card,
                              (double) budget / (double) kGiB, (double) full / (double) kGiB);
        }
    }
    return {};
}

uint64_t Gemma4Model::position_bytes(int card) const {
    const Geometry& g = pack_.geo;
    uint64_t n = 0;
    for (int l = 0; l < g.n_layers; ++l)
        if (card_of(l) == card && !g.swa[(size_t) l]) {
            const LayerShape s = g.shape(l);
            n += (uint64_t) s.n_kv * s.hd * kv_elem_bytes(kv_) * (s.one ? 1 : 2);
        }
    return n;
}

uint64_t Gemma4Model::rings_bytes(int card) const {
    const Geometry& g = pack_.geo;
    uint64_t n = 0;
    for (int l = 0; l < g.n_layers; ++l)
        if (card_of(l) == card && g.swa[(size_t) l]) {
            const LayerShape s = g.shape(l);
            n += ((uint64_t) s.window + kChunk) * s.n_kv * s.hd * kv_elem_bytes(kv_) * (s.one ? 1 : 2);
        }
    return n;
}

bool Gemma4Model::experts_off() const {
    for (int card = 0; card < (split() ? 2 : 1); ++card)
        if (experts_[(size_t) card] && experts_[(size_t) card]->off_card()) return true;
    return false;
}

int Gemma4Model::window_rows() const {
    return gemma4::window_rows(sessions(), (pooled_ || !pack_.geo.moe()) && !experts_off());
}

uint64_t Gemma4Model::pool_room(int card) const {
    core::OnDevice here(card_device(card));
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    return free_b > pool_spare_[(size_t) card] ? free_b - pool_spare_[(size_t) card] : 0;
}

// [vision] ENC runs between calls, each of which syncs its stream: nothing reads the prompt path's buffers until refill.
bool Gemma4Model::lend_room(uint64_t bytes, std::string& err) {
    core::OnDevice here(device_);   // the encoder and the lent prompt path belong to the first card
    if (prompt_) {
        prompt_->park();
        parked_ = true;
    }
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    if (free_b >= bytes + card_spare_) return true;
    refill();
    err = "no device memory for the image encoder (" + std::to_string((unsigned long long) (bytes >> 20)) + " MiB beside the card's " +
          std::to_string((unsigned long long) (card_spare_ >> 20)) + " MiB spare; " + std::to_string((unsigned long long) (free_b >> 20)) +
          " MiB free with the prompt path's buffers lent)";
    return false;
}

void Gemma4Model::refill() {
    if (!parked_) return;
    core::OnDevice here(device_);
    parked_ = false;
    std::string err;
    if (prompt_ && !prompt_->unpark(err)) {
        // no prompt may run without them: the card is out of memory it just had
        basalt::log::error("basalt gemma4", "the prompt path's buffers lent to the image encoder cannot come back to the card: %s",
                           err.c_str());
        std::abort();
    }
}

}  // namespace basalt::models::gemma4
