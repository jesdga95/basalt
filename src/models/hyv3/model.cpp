// src/models/hyv3/model.cpp - loads a hyv3 pack onto the GPU and opens the expert tier, then makes one session.
#include "models/hyv3/model.hpp"

#include "basalt/artifact/gguf_reader.hpp"   // ggml_type_name
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/log.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/program/flag_rules.hpp"
#include "models/hyv3/kernels/ops.hpp"
#include "models/hyv3/session.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <memory>
#include <string>

namespace basalt::models::hyv3 {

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

Hyv3Model::~Hyv3Model() {
    tier_.reset();   // the tier writes through the pinned rows
    for (auto& [name, t] : dev_)
        if (t.ptr) cudaFree(t.ptr);
    if (h_rows_) cudaFreeHost(h_rows_);
    if (read_fd_ >= 0) platform::close_fd(read_fd_);
}

bool Hyv3Model::load(const std::string& path, core::LoadPlan& plan, std::string& err) {
    if (!open_pack(path, pack_, err)) return false;
    path_ = path;
    if (cudaGetDevice(&device_) != cudaSuccess) device_ = 0;
    const Geometry& g = pack_.geo;
    desc_.arch = "hyv3";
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
    basalt::log::info("basalt hyv3", "%d layers: %zu dense tensors, %.2f MiB on the GPU; %zu of them with %d experts", g.n_layers,
                      dev_.size(), (double) total / (1024.0 * 1024.0), (size_t) std::count(g.kinds.begin(), g.kinds.end(), 'E'),
                      g.n_expert);
    return true;
}

bool Hyv3Model::check_expert_layouts(std::string& err) {
    const Geometry& g = pack_.geo;
    if (g.n_used > kMaxExpertsPerToken) {
        err = "hyv3: the pack routes every token to " + std::to_string(g.n_used) + " experts; the expert sum covers " +
              std::to_string(kMaxExpertsPerToken);
        return false;
    }
    const int W = g.n_embd;
    if (W % 256) {
        err = "hyv3: a width of " + std::to_string(W) + " is not whole 256-value tiles";
        return false;
    }
    elayouts_.assign((size_t) g.n_layers, {});
    for (int l = 0; l < g.n_layers; ++l) {
        const ExpertLayer& e = l < (int) pack_.experts.size() ? pack_.experts[(size_t) l] : kNoExperts;
        if (!e.blob_bytes) continue;
        const std::string types = std::string(ggml_type_name((uint32_t) e.gu_type)) + " gate and up, " + ggml_type_name((uint32_t) e.d_type) + " down";
        if (!kernels::native_expert_supported(e.gu_type, e.d_type, W, g.n_ff_exp)) {
            err = "hyv3: layer " + std::to_string(l) + "'s experts (" + types + ", " + std::to_string(W) + " x " +
                  std::to_string(g.n_ff_exp) + ") have no grouped kernel for the card";
            return false;
        }
        kernels::NativeExpertLayout L = kernels::native_expert_layout(e.gu_type, e.d_type, W, g.n_ff_exp);
        // the blob may be padded to whole blocks and 16 bytes: the rows and the tail are the layout's
        if (e.blob_bytes != L.bytes && e.blob_bytes != kernels::native_expert_stride(e.gu_type, L.bytes)) {
            err = "hyv3: layer " + std::to_string(l) + "'s expert blob is " + std::to_string(e.blob_bytes) + " bytes; its " + types +
                  " rows at " + std::to_string(W) + " x " + std::to_string(g.n_ff_exp) + " come to " + std::to_string(L.bytes);
            return false;
        }
        elayouts_[(size_t) l] = L;
    }
    return true;
}

model::PeerHooks* Hyv3Model::peer() const { return tier_.get(); }

core::ExpertTierSpec Hyv3Model::tier_spec() const {
    const Geometry& g = pack_.geo;
    core::ExpertTierSpec s;
    s.area = "basalt hyv3";
    s.name = "hyv3";
    s.n_layers = g.n_layers;
    s.n_expert = g.n_expert;
    s.top_k = g.n_used;
    s.n_embd = g.n_embd;
    s.n_ff = g.n_ff_exp;
    for (int l = 0; l < s.n_layers; ++l) {
        const ExpertLayer& e = l < (int) pack_.experts.size() ? pack_.experts[(size_t) l] : kNoExperts;
        core::ExpertTierSpec::Layer L;
        L.gu_type = e.gu_type;
        L.d_type = e.d_type;
        L.offset = e.offset;
        L.blob_bytes = e.blob_bytes;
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

bool Hyv3Model::ensure_tier(core::LoadPlan& reads, std::string& err) {
    if (tier_ || pack_.experts.empty()) return true;
    // the session (its caches and the window scratch) is on the card already: the tier plans around what is left, beside the
    // kernel modules still to load
    const program::VramReserve reserve = program::resolve_vram_reserve(req_.vram_reserve_given, req_.vram_reserve_mib,
                                                                       models::kHyv3Reserve.mib, kScratchReserveMib);
    program::log_vram_reserve("basalt hyv3", reserve);
    req_.vram_reserve_mib = reserve.mib;
    const int W = geo().n_embd;
    constexpr unsigned kPinned = cudaHostAllocMapped | cudaHostAllocPortable;
    if (cudaHostAlloc(reinterpret_cast<void**>(&h_rows_), (size_t) kBlockTokens * geo().n_used * W * sizeof(float), kPinned) != cudaSuccess) {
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
    // The free VRAM the driver reports can exceed what the arena's segments then map: an arena that does not map opens again
    // with a larger reserve.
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
        basalt::log::warn("basalt hyv3", "expert arena did not map (%s): reserve raised to %d MiB", err.c_str(), req_.vram_reserve_mib);
    }
}

model::Result Hyv3Model::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                              std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (req.paths.empty()) return {model::Status::Error, "hyv3: no model path"};
    std::string err;
    if (!load(req.paths.front(), reads, err)) return {model::Status::Error, "hyv3: " + err};
    const Geometry& g = geo();
    // the release is read at 8,192 positions unless --max-context asks for more
    context_ = req.max_context > 0 ? req.max_context : std::min<int64_t>(g.context_length > 0 ? g.context_length : 8192, 8192);
    req_ = req;
    req_.sessions = 1;
    cache_bytes_ = state_bytes(g, (uint64_t) context_);
    std::unique_ptr<model::ModelSession> s = make_session(*this, err);
    if (!s) return {model::Status::Error, err};
    if (!ensure_tier(reads, err)) return {model::Status::Error, "hyv3: " + err};
    sessions.push_back(std::move(s));
    return {};
}

model::Result Hyv3Model::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>&) {
    std::string err;
    if (tier_ && !tier_->attach(err)) return {model::Status::Error, "hyv3: " + err};
    return {};
}

const DevTensor* Hyv3Model::tensor(const std::string& name) const {
    auto it = dev_.find(name);
    return it == dev_.end() ? nullptr : &it->second;
}

}  // namespace basalt::models::hyv3
