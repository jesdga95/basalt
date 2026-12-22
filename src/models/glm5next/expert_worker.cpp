#include "models/glm5next/expert_worker.hpp"
#include "models/glm5next/pack.hpp"
#include "basalt/core/native_expert_worker.hpp"

namespace basalt::models::glm5next {
std::unique_ptr<core::ExpertWorkerExecutor> make_expert_worker(const std::string& path,
                                                              const core::ExpertStore& store, std::string& err) {
    Pack pack;
    if (!open_pack(path, pack, err)) return nullptr;
    const auto& g = pack.geo;
    core::NativeWorkerSpec spec{g.n_embd, g.n_ff_exp, g.n_used, g.n_expert, {}};
    spec.layers.resize(g.n_model_layers());
    for (int l = g.leading_dense; l < g.n_model_layers(); ++l) {
        const auto& layer = pack.experts.at(l);
        const float limit = (size_t)l < g.clamp_exp.size() ? g.clamp_exp[l] : 0.f;
        spec.layers[l] = {layer.gu_type, layer.d_type, layer.blob_bytes, limit};
    }
    return core::make_native_expert_worker(std::move(spec), store, err);
}
}  // namespace basalt::models::glm5next
