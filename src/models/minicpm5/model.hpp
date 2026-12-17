#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/head_draws.hpp"
#include "basalt/core/tier_reports.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/model/adapter.hpp"

#include <array>
#include <stdexcept>

namespace basalt::models::minicpm5 {

namespace wg = kernels::wgemm;
using model::Result;
using model::Status;
using Sessions = std::vector<std::unique_ptr<model::ModelSession>>;
constexpr int Layers = 28, H = 2048, Vocab = 130560, Experts = 160, Used = 16, FF = 512;
constexpr int Heads = 32, KvHeads = 2, D = 128, Q = Heads * D, KV = KvHeads * D;
constexpr int Dense = 8192, MaxContext = 524288;
constexpr uint64_t Blob = 3ull * H * FF / 64 * 36 + 16;
constexpr float Eps = 1e-6f, Theta = 5000000.f, Scale = 3.66f;

std::unique_ptr<model::ModelAdapter> make_adapter();
model::ModelDesc description();
inline void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
inline Result error(const std::string& msg) { return {Status::Error, "minicpm5: " + msg}; }

struct Layer {
    const float *attn_norm = nullptr, *ffn_norm = nullptr, *bias = nullptr;
    const uint16_t* router = nullptr;
    wg::Call qkv, output, gate_up, down;
    uint16_t *keys = nullptr, *values = nullptr;
};

// For a single row each selected expert is its own group. dst keeps the router's slot order.
struct Groups {
    unsigned long long ptr[Used];
    int32_t start[Used + 1], dst[Used], tok[Used], count;
};

struct Staging {
    int32_t ids[Used];
    float x[H], rows[Used * H];
    Groups groups[2];
};

class Model final : public model::LoadedModel {
public:
    ~Model() override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return capacity; }
    Result plan(const model::LoadRequest&, core::LoadPlan&, Sessions&) override;
    Result attach(const model::LoadRequest&, Sessions&) override;
    const Layer& layer(size_t i) const { return layers[i]; }
    void forward(int32_t token, int pos, bool head);
    void* take(size_t bytes);
    template<class T> T* alloc(size_t n) { return static_cast<T*>(take(n * sizeof(T))); }

    cudaStream_t stream = nullptr;
    std::unique_ptr<core::ExpertTier> tier;
    int capacity = 0;
    float *logits = nullptr, *lp_scratch = nullptr, *lp_out = nullptr;
    int32_t *history = nullptr, *pick = nullptr;
private:
    void routed(int layer);
    void tiles(int bank);
    model::ModelDesc desc_ = description();
    std::vector<void*> owned;
    int fd = -1;
    std::array<Layer, Layers> layers{};
    wg::Workspace workspace;
    wg::Call head;
    const void* embedding = nullptr;
    const float* final_norm = nullptr;
    Staging* host = nullptr;
    Groups* groups = nullptr;
    int32_t *input = nullptr, *pos3 = nullptr, *ids = nullptr;
    uint16_t *residual = nullptr, *xh = nullptr, *hidden = nullptr;
    void *act = nullptr, *intermediate = nullptr;
    float *x = nullptr, *qgate = nullptr, *k = nullptr, *v = nullptr, *query = nullptr, *scratch = nullptr;
    float *scores = nullptr, *weights = nullptr, *shared = nullptr, *pairs = nullptr, *gate = nullptr, *up = nullptr;
};

class Session final : public model::ModelSession {
public:
    explicit Session(Model& model);
    Result decode_window(const model::DecodeRequest&) override;
    Result prefill_chunk(const model::PrefillRequest&) override;
    size_t running_bytes() const override { return 2 * sizeof(int64_t); }
    Result running_state(int64_t, bool, core::RunningState&) override;
    Result running_restored(int64_t, const uint8_t*) override;
    size_t cells_bytes(int64_t positions) const override { return (size_t) positions * Layers * KV * 2 * sizeof(uint16_t); }
    Result save_cells(std::vector<core::ConversationKv>&, int64_t) override;
    Result restore_cells(const std::vector<core::ConversationKv>&, int64_t) override;
    Result set_logit_bias(const float*) override;
    Result copy_logits(int, float*) override;
    Result resample_row(int, const uint32_t*, const float*, int32_t&) override;
    Result row_logprobs(int, int, const int32_t*, int, float*) override;
    std::pair<int,int> routed_experts() const override { return {Experts, Used}; }
    ExpertCounts expert_counts() const override { return core::tier_counts(tiers); }
    std::vector<CardExperts> experts_by_card() const override { return core::tier_cards(tiers); }
    bool expert_map(int64_t& n, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override {
        return core::tier_map(tiers, n, homes, routed);
    }
    std::string info_words() const override { return core::tier_info_words(tiers, "kv=fp16"); }
private:
    Model& m;
    core::ExpertTier* tiers[1];
    core::HeadDraws draws;
    core::HeadRows rows;
    kernels::SamplerParams sampling;
    int valid = 0;
    Result validate(int64_t pos, const int32_t* tokens, int n) const;
};

}  // namespace basalt::models::minicpm5
