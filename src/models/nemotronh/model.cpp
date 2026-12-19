// src/models/nemotronh/model.cpp - loads a nemotronh pack onto the GPU and opens the expert tier, then makes one session.
#include "models/nemotronh/model.hpp"

#include "basalt/artifact/gguf_reader.hpp"   // ggml_type_name
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/log.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/program/flag_rules.hpp"
#include "models/nemotronh/kernels/ops.hpp"
#include "models/nemotronh/session.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <memory>
#include <string>

namespace basalt::models::nemotronh {

namespace {
constexpr uint64_t kModuleRoom = 1ull << 28;        // kernel modules still to load when the tier opens
constexpr int kScratchReserveMib = 512;             // the card the pass's per-window scratch keeps for itself
constexpr uint64_t kExpertLendSegment = 256ull << 20;
constexpr int kArenaRetries = 8;          // reopenings of an expert arena that did not map
constexpr int kArenaRetryStepMib = 512;   // the reserve each reopening adds
constexpr int kClaimsPerRow = 128;
constexpr int kVictimHalfLife = 256;
constexpr int kAdmitMargin = 2;
const ExpertLayer kNoExperts{};
}  // namespace

NemotronModel::~NemotronModel() {
    tier_.reset();   // the tier writes through the pinned rows
    for (auto& [name, t] : dev_)
        if (t.ptr) cudaFree(t.ptr);
    if (h_rows_) cudaFreeHost(h_rows_);
    if (h_act_) cudaFreeHost(h_act_);
    if (read_fd_ >= 0) platform::close_fd(read_fd_);
}

bool NemotronModel::load(const std::string& path, core::LoadPlan& plan, std::string& err) {
    if (!open_pack(path, pack_, err)) return false;
    path_ = path;
    if (cudaGetDevice(&device_) != cudaSuccess) device_ = 0;
    const Geometry& g = pack_.geo;
    desc_.arch = "nemotronh";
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
    read_fd_ = platform::open_fd_utf8(path);
    if (read_fd_ < 0) {
        err = "cannot open " + path;
        return false;
    }
    // every tensor but the token embedding to the device; the embedding is read per token from the file
    uint64_t total = 0;
    const int file = plan.file_fd(read_fd_);
    for (const auto& [name, t] : pack_.tensors) {
        if (name == "token_embd.weight") continue;
        DevTensor d;
        d.name = name;
        d.type = t.type;
        d.bytes = t.bytes;
        d.shape = t.shape;
        if (cudaMalloc(&d.ptr, d.bytes) != cudaSuccess) {
            err = "out of device memory loading " + name;
            return false;
        }
        core::LoadItem it;
        it.file = file;
        it.off = t.offset;
        it.bytes = t.bytes;
        it.dev = d.ptr;
        it.device = device_;
        it.conv = core::Conv::Copy;
        plan.add(it);
        total += d.bytes;
        dev_.emplace(name, std::move(d));
    }
    if (!check_expert_layouts(err)) return false;
    basalt::log::info("basalt nemotronh", "%s: %zu dense tensors, %.2f MiB on the GPU; %d Mamba-2, %d attention, %d MoE, %d MLP layers",
                      g.kinds.c_str(), dev_.size(), (double) total / (1024.0 * 1024.0), g.count('M'), g.count('*'), g.count('E'),
                      g.count('-'));
    return true;
}

bool NemotronModel::check_expert_layouts(std::string& err) {
    const Geometry& g = pack_.geo;
    if (g.n_used > kMaxExpertsPerToken) {
        err = "nemotronh: the pack routes every token to " + std::to_string(g.n_used) + " experts; the expert sum covers " +
              std::to_string(kMaxExpertsPerToken);
        return false;
    }
    const int W = g.expert_io();
    if (g.latent > 0 && g.latent != W) {
        err = "nemotronh: a latent width of " + std::to_string(g.latent) + " is not whole 256-value tiles";
        return false;
    }
    elayouts_.assign((size_t) g.n_all(), {});
    for (int l = 0; l < g.n_all(); ++l) {
        const ExpertLayer& e = l < (int) pack_.experts.size() ? pack_.experts[(size_t) l] : kNoExperts;
        if (!e.blob_bytes) continue;
        const std::string types = std::string(ggml_type_name((uint32_t) e.gu_type)) + " up, " + ggml_type_name((uint32_t) e.d_type) + " down";
        if (!kernels::native_expert_supported(e.gu_type, e.d_type, W, g.n_ff_exp)) {
            err = "nemotronh: layer " + std::to_string(l) + "'s experts (" + types + ", " + std::to_string(W) + " x " +
                  std::to_string(g.n_ff_exp) + ") have no grouped kernel for the card";
            return false;
        }
        kernels::NativeExpertLayout L = kernels::native_expert_layout(e.gu_type, e.d_type, W, g.n_ff_exp);
        kernels::native_expert_gateless(L, 0.0f);
        // the blob may be padded to whole blocks and 16 bytes (the NVFP4 packs are): the rows and the tail are the layout's
        if (e.blob_bytes != L.bytes && e.blob_bytes != kernels::native_expert_stride(e.gu_type, L.bytes)) {
            err = "nemotronh: layer " + std::to_string(l) + "'s expert blob is " + std::to_string(e.blob_bytes) + " bytes; its " +
                  types + " rows at " + std::to_string(W) + " x " + std::to_string(g.n_ff_exp) + " come to " + std::to_string(L.bytes);
            return false;
        }
        elayouts_[(size_t) l] = L;
    }
    return true;
}

model::PeerHooks* NemotronModel::peer() const { return tier_.get(); }

core::ExpertTierSpec NemotronModel::tier_spec() const {
    const Geometry& g = pack_.geo;
    core::ExpertTierSpec s;
    s.area = "basalt nemotronh";
    s.name = "nemotronh";
    s.n_layers = mtp_on() ? g.n_all() : g.n_layers;   // the MTP block's experts only when it drafts
    s.n_expert = g.n_expert;
    s.top_k = g.n_used;
    s.n_embd = g.expert_io();   // the experts read and write the latent width, in whole tiles
    s.n_ff = g.n_ff_exp;
    for (int l = 0; l < s.n_layers; ++l) {
        const ExpertLayer& e = l < (int) pack_.experts.size() ? pack_.experts[(size_t) l] : kNoExperts;
        core::ExpertTierSpec::Layer L;
        L.gu_type = e.gu_type;
        L.d_type = e.d_type;
        L.offset = e.offset;
        L.blob_bytes = e.blob_bytes;
        L.relu2 = true;
        s.layers.push_back(L);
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
    return s;
}

bool NemotronModel::ensure_tier(core::LoadPlan& reads, std::string& err) {
    if (tier_ || pack_.experts.empty()) return true;
    // the session (its caches, the window scratch, the prompt path and its MMQ tiles) is on the card already: the tier
    // plans around what is left, beside the kernel modules still to load
    const program::VramReserve reserve = program::resolve_vram_reserve(req_.vram_reserve_given, req_.vram_reserve_mib,
                                                                       models::kNemotronhReserve.mib, kScratchReserveMib);
    program::log_vram_reserve("basalt nemotronh", reserve);
    req_.vram_reserve_mib = reserve.mib;
    const int W = geo().expert_io();
    constexpr unsigned kPinned = cudaHostAllocMapped | cudaHostAllocPortable;
    if (cudaHostAlloc(reinterpret_cast<void**>(&h_rows_), (size_t) kBlockTokens * geo().n_used * W * sizeof(float), kPinned) != cudaSuccess ||
        cudaHostAlloc(reinterpret_cast<void**>(&h_act_), (size_t) kBlockTokens * W * sizeof(float), kPinned) != cudaSuccess) {
        err = "cannot allocate the pinned expert rows";
        return false;
    }
    if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&h_rows_dev_), h_rows_, 0) != cudaSuccess) {
        err = "cannot map the pinned expert rows for the card";
        return false;
    }
    core::ExpertTier::Reserve r;
    r.copies = kModuleRoom;
    r.homes = kModuleRoom;
    r.beside_homes = 0;
    r.modules = kModuleRoom;
    // The free VRAM the driver reports can exceed what the arena's segments then map: an arena that does not map
    // opens again with a larger reserve.
    for (int attempt = 0;; ++attempt) {
        tier_ = std::make_shared<core::ExpertTier>(tier_spec());
        core::LoadPlan trial = reads;
        err.clear();
        if (tier_->open(r, h_rows_, trial, err)) {
            reads = std::move(trial);
            return true;
        }
        tier_.reset();
        if (attempt >= kArenaRetries || err.find("cudaMalloc failed") == std::string::npos) return false;
        req_.vram_reserve_mib += kArenaRetryStepMib;
        basalt::log::warn("basalt nemotronh", "expert arena did not map (%s): reserve raised to %d MiB", err.c_str(),
                          req_.vram_reserve_mib);
    }
}

model::Result NemotronModel::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                                  std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (req.paths.empty()) return {model::Status::Error, "nemotronh: no model path"};
    std::string err;
    if (!load(req.paths.front(), reads, err)) return {model::Status::Error, "nemotronh: " + err};
    const Geometry& g = geo();
    context_ = req.max_context > 0 ? req.max_context : g.context_length;
    if (context_ <= 0) context_ = 8192;
    req_ = req;
    req_.sessions = 1;
    cache_bytes_ = state_bytes(g, (uint64_t) context_);
    std::unique_ptr<model::ModelSession> s = make_session(*this, err);
    if (!s) return {model::Status::Error, err};
    if (!ensure_tier(reads, err)) return {model::Status::Error, "nemotronh: " + err};
    sessions.push_back(std::move(s));
    return {};
}

model::Result NemotronModel::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>&) {
    std::string err;
    if (tier_ && !tier_->attach(err)) return {model::Status::Error, "nemotronh: " + err};
    return {};
}

const DevTensor* NemotronModel::tensor(const std::string& name) const {
    auto it = dev_.find(name);
    return it == dev_.end() ? nullptr : &it->second;
}

}  // namespace basalt::models::nemotronh
