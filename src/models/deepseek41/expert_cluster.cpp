#include "models/deepseek41/expert_cluster.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/dspark.hpp"
#include "models/deepseek41/ops_kernels_internal.hpp"

#include "basalt/core/expert_cluster.hpp"
#include "basalt/core/expert_cache.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <limits>

namespace basalt::models::deepseek41 {
model::Result DsModel::configure_cluster(const model::LoadRequest& req) {
    if (!req.expert_cluster.empty() &&
        (req.gpus.cards.size() != 1 || req.gpus.mode != program::GpuMode::One ||
         req.sessions < 1 || req.sessions > 2 || req.route.tail_skip || req.route.prior != 0 ||
         req.ple_io == "ram"))
        return {model::Status::Refused,
                "deepseek41: expert cluster requires one coordinator GPU, one or two sessions, complete routing and direct Engram reads"};
    if (!req.expert_cluster.empty() && req.sessions > 1 && req.spec != 0)
        return {model::Status::Refused, "deepseek41: multiple expert cluster sessions require --spec 0"};
    if (!req.expert_cluster.empty() && req.spec >= 2 &&
        (!req.draft || req.spec > kDsparkBlock + 1 ||
         (req.drafter_device >= 0 && req.drafter_device != req.gpus.cards.front().device)))
        return {model::Status::Refused,
                "deepseek41: expert cluster speculation requires DSpark on the coordinator GPU and a window of at most six"};
    if (req.diag_rows && (req.expert_cluster.empty() ||
        (req.diag_rows != 8 && req.diag_rows != 1024)))
        return {model::Status::Refused, "deepseek41: --diag-rows expects 8 or 1024 with expert workers"};
    cluster_wide_prefill_ = !req.expert_cluster.empty() && req.diag_rows != 8 &&
                            (req.spec < 2 || req.diag_rows == 1024);
    if (!req.expert_cluster.empty() && req.vision && !cluster_wide_prefill_)
        return {model::Status::Refused, "deepseek41: expert cluster vision requires batched prefill and --spec 0"};
    if (cluster_wide_prefill_ && req.spec >= 2)
        return {model::Status::Refused, "deepseek41: experimental wide cluster prefill requires speculation disabled"};
    return {};
}

namespace {
bool native_worker_spec(const Pack& pack, core::NativeWorkerSpec& spec, std::string& err) {
    const auto& g = pack.geo;
    spec = {g.n_embd, g.n_ff_exp, g.n_used, g.n_expert, {}, true};
    for (int l = 0; l < g.n_layers; ++l) {
        const auto& layer = pack.experts[l];
        if (layer.has_per_expert() ||
            !kernels::native_expert_supported(layer.gu_type, layer.d_type, g.n_embd, g.n_ff_exp)) {
            err = "deepseek41: expert cluster requires uniform native expert formats within each layer";
            return false;
        }
        const float clamp = g.clamp_exp.at(l);
        if (kernels::native_expert_layout(layer.gu_type, layer.d_type, g.n_embd, g.n_ff_exp, clamp).bytes !=
            layer.blob_bytes) {
            err = "deepseek41: expert cluster layout size mismatch at layer " + std::to_string(l);
            return false;
        }
        spec.layers.push_back({layer.gu_type, layer.d_type, layer.blob_bytes, clamp});
    }
    return true;
}
}

bool cluster_expert_catalog(const Pack& pack, core::ExpertCatalog& out, std::string& err) {
    out = {};
    core::NativeWorkerSpec spec;
    if (!native_worker_spec(pack, spec, err)) return false;
    core::ExpertCatalog catalog;
    catalog.width = (uint32_t)spec.width;
    catalog.picks = (uint32_t)spec.picks;
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    for (uint32_t layer = 0; layer < spec.layers.size(); ++layer) {
        const auto& layout = pack.experts[layer];
        ranges.emplace_back(layout.offset, layout.offset + (uint64_t)spec.experts * layout.blob_bytes);
        for (uint32_t expert = 0; expert < (uint32_t)spec.experts; ++expert) {
            catalog.experts.push_back({{core::ExpertSet::Main, layer, expert}, layout.blob_bytes,
                                       pack.experts_range.offset + layout.blob_offset((int)expert)});
        }
    }
    const core::FileRange profile(basalt::platform::install_root() + "/data/profiles/deepseek41-cluster.prof");
    if (profile.exists()) {
        std::vector<std::pair<int32_t, int32_t>> ranked;
        int64_t slots = 0;
        if (!core::read_expert_profile(core::FileRange(profile.path, 0, profile.size()),
                                       spec.layers.size(), spec.experts, ranked, slots, err)) return false;
        for (uint32_t rank = 0; rank < ranked.size(); ++rank) {
            const auto [layer, expert] = ranked[rank];
            auto& blob = catalog.experts[(size_t)layer * spec.experts + expert];
            if (blob.priority != UINT32_MAX) { err = "duplicate expert in cluster profile"; return false; }
            blob.priority = rank;
        }
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].first < ranges[i - 1].second) {
            err = "deepseek41: overlapping expert layers";
            return false;
        }
    }
    std::vector<uint8_t> layout;
    if (!pack.file.read("experts.layout", layout, err)) return false;
    catalog.layout_identity = core::sha256(layout.data(), layout.size());
    out = std::move(catalog);
    return true;
}

std::unique_ptr<core::ExpertWorkerExecutor> make_expert_worker(const std::string& path,
                                                              const core::ExpertStore& store, std::string& err) {
    Pack pack;
    core::NativeWorkerSpec spec;
    if (!open_pack(path, pack, err) || !native_worker_spec(pack, spec, err)) return nullptr;
    return core::make_native_expert_worker(std::move(spec), store, err);
}

model::Result DsModel::connect_cluster() {
    std::string err;
    core::ExpertClusterConfig config;
    core::ExpertCatalog catalog;
    if (!core::read_expert_cluster(tiers_.expert_cluster, config, err) || !cluster_expert_catalog(pack_, catalog, err))
        return {model::Status::Error, err};
    if (cluster_wide_prefill_ && !open_prompt_host(err))
        return {model::Status::Error, err};
    auto cluster = core::open_expert_cluster(pack_.file, catalog, config, err);
    if (!cluster) return {model::Status::Error, err};

    const TensorRef* embedding = pack_.find("token_embd.weight");
    const auto host = std::find_if(config.resources.begin(), config.resources.end(),
                                  [&](const auto& resource) { return resource.host == config.coordinator_host; });
    if (!embedding || !embedding->bytes || embedding->bytes > std::numeric_limits<size_t>::max() ||
        host == config.resources.end())
        return {model::Status::Error, "deepseek41: invalid resident embedding tensor or coordinator host"};
    const uint64_t reserve = std::max(host->ram.reserved, platform::ram_reserve());
    platform::HostMemory memory;
    if (!platform::host_available_memory(memory) || memory.available < reserve ||
        embedding->bytes > memory.available - reserve)
        return {model::Status::Refused, "deepseek41: coordinator RAM reserve cannot admit resident embeddings"};
    std::vector<uint8_t> rows(static_cast<size_t>(embedding->bytes));
    if (!platform::pread_all(embd_fd_, rows.data(), embedding->bytes, embedding->offset))
        return {model::Status::Error, "deepseek41: cannot load resident token embeddings"};
    if (!platform::host_available_memory(memory) || memory.available < reserve)
        return {model::Status::Refused, "deepseek41: coordinator RAM reserve lost after embedding load"};
    resident_embeddings_ = std::move(rows);
    cluster_ = std::move(cluster);
    basalt::log::info("basalt deepseek41", "resident token embeddings: bytes=%llu RAM_available=%llu RAM_reserve=%llu",
                      (unsigned long long)embedding->bytes, (unsigned long long)memory.available,
                      (unsigned long long)reserve);
    basalt::log::info("basalt deepseek41", "expert cluster admitted %zu workers; coordinator holds no routed expert weights",
                      config.workers.size());
    return {};
}

bool KernelOps::ensure_cluster_staging(std::string& err) {
    if (h_x_) return true;
    static_assert(kMaxT <= core::kExpertComputeTokens);
    constexpr unsigned mapped = cudaHostAllocPortable | cudaHostAllocMapped;
    const size_t result_bytes = kMaxT * (size_t)g_.n_used * g_.n_embd * sizeof(float);
    float* host_activations = nullptr;
    if (!sc_->host((void**)&host_activations, kMaxT * (size_t)g_.n_embd * sizeof(float), mapped) ||
        !sc_->host((void**)&h_ids_, kMaxT * (size_t)g_.n_used * sizeof(int32_t), mapped) ||
        !sc_->alloc((void**)&ex_rows_, result_bytes) ||
        !sc_->host((void**)&h_rows_, result_bytes, cudaHostAllocPortable) ||
        cudaEventCreateWithFlags(&cluster_stage_ready_, cudaEventDisableTiming) != cudaSuccess ||
        cudaHostGetDevicePointer((void**)&d_x_host_, host_activations, 0) != cudaSuccess ||
        cudaHostGetDevicePointer((void**)&d_ids_host_, h_ids_, 0) != cudaSuccess) {
        err = "deepseek41: cannot allocate expert cluster staging";
        return false;
    }
    h_x_ = host_activations;
    return true;
}

bool KernelOps::routed_experts_batch(int layer, int64_t pos, int tokens, const float* x, const int32_t* ids,
                                     const float* weights, int picks, float* out, int width, void* stream,
                                     std::string& err) {
    if (!m_.cluster_wide_prefill())
        return LayerOps::routed_experts_batch(layer, pos, tokens, x, ids, weights, picks, out, width, stream, err);
    if (tokens < 1 || tokens > (int)core::kExpertPrefillTokens) {
        err = "deepseek41: cluster prefill block exceeds the transport bound";
        return false;
    }

    const auto st = (cudaStream_t)stream;
    auto check = [&](cudaError_t code) {
        if (code == cudaSuccess) return true;
        err = std::string("deepseek41: cluster prefill transfer: ") + cudaGetErrorString(code);
        return false;
    };
    core::ExpertComputeRequest request;
    request.layer = (uint32_t)layer;
    request.width = (uint32_t)width;
    request.tokens = (uint32_t)tokens;
    request.picks = (uint32_t)picks;
    namespace mmq = basalt::prefill::mmq;
    const size_t payload = mmq::q8_payload_bytes(tokens, width);
    if (payload != core::expert_prefill_q8_bytes(request.width, request.tokens)) {
        err = "deepseek41: prefill wire shape disagrees with MMQ";
        return false;
    }
    if (!cluster_prefill_q8_ && !check(cudaMalloc(&cluster_prefill_q8_, mmq::q8_bytes(core::kExpertPrefillTokens, width))))
        return false;
    request.q8.resize(payload);
    request.weights.resize((size_t)tokens * picks);
    std::vector<int32_t> host_ids((size_t)tokens * picks);
    const size_t bytes = (size_t)tokens * width * sizeof(float);
    mmq::quantize(x, nullptr, cluster_prefill_q8_, m_.pack().experts[(size_t)layer].gu_type,
                  width, width, tokens, st);
    if (!check(cudaMemcpyAsync(request.q8.data(), cluster_prefill_q8_, payload, cudaMemcpyDeviceToHost, st)) ||
        !check(cudaMemcpyAsync(request.weights.data(), weights, request.weights.size() * sizeof(float), cudaMemcpyDeviceToHost, st)) ||
        !check(cudaMemcpyAsync(host_ids.data(), ids, host_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, st)) ||
        !check(core::window_sync::host_sync(st))) {
        (void)cudaStreamSynchronize(st);
        return false;
    }
    request.routes.reserve(host_ids.size());
    for (uint32_t row = 0; row < host_ids.size(); ++row)
        request.routes.push_back({(uint32_t)host_ids[row], row});
    std::vector<float> partial;
    if (!m_.cluster()->execute(request, partial, err) ||
        !check(cudaMemcpyAsync(out, partial.data(), bytes, cudaMemcpyHostToDevice, st)) ||
        !check(core::window_sync::host_sync(st))) return false;
    core::progress_beat();
    return true;
}

bool KernelOps::cluster_routed(int layer, int tokens, const float* weights, float* out, float* shared,
                               void* stream, std::string& err) {
    auto* cluster = m_.cluster();
    if (!cluster || tokens < 1 || tokens > kMaxT) {
        err = "deepseek41: expert cluster is unavailable or window exceeds its staging";
        return false;
    }
    const auto st = (cudaStream_t)stream;
    const auto check = [&](cudaError_t result) {
        if (result == cudaSuccess) return true;
        err = std::string("deepseek41: expert cluster staging: ") + cudaGetErrorString(result);
        return false;
    };
    if (!check(cluster_stage_status_) || !check(core::window_sync::host_sync(cluster_stage_ready_))) return false;
    const int width = g_.n_embd, picks = g_.n_used;
    core::ExpertComputeRequest request;
    request.layer = (uint32_t)layer;
    request.width = (uint32_t)width;
    request.tokens = (uint32_t)tokens;
    request.picks = (uint32_t)picks;
    request.activations.assign(h_x_, h_x_ + (size_t)tokens * width);
    for (int i = 0; i < tokens * picks; ++i)
        request.routes.push_back({(uint32_t)h_ids_[i], (uint32_t)i});
    std::vector<float> rows;
    if (!cluster->execute(request, rows, err)) return false;
    std::copy(rows.begin(), rows.end(), h_rows_);
    if (!check(cudaMemcpyAsync(ex_rows_, h_rows_, rows.size() * sizeof(float), cudaMemcpyHostToDevice, st)))
        return false;
    if (tokens == 1) {
        RowPtrs ptrs{};
        for (int i = 0; i < picks; ++i) ptrs.p[i] = ex_rows_ + (size_t)i * width;
        weighted_sum_row_ptrs(ptrs, weights, picks, width, out, st, shared);
    } else {
        WindowRowPtrs ptrs{};
        for (int i = 0; i < tokens * picks; ++i) ptrs.p[i] = ex_rows_ + (size_t)i * width;
        weighted_sum_window(ptrs, weights, tokens, picks, width, out, st, shared);
    }
    if (!check(core::window_sync::host_sync(st))) return false;
    core::progress_beat();
    return true;
}
}
