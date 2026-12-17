#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/head_draws.hpp"
#include "basalt/core/mapped_table.hpp"
#include "basalt/core/tier_reports.hpp"
#include "basalt/kernels/gqa_attn.hpp"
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

inline model::KvFormats cache_formats() { return {{"fp16"}, {"int8", true}}; }

constexpr size_t cache_data_bytes(size_t n, bool int8) { return n * KV * (int8 ? 1 : sizeof(uint16_t)); }
constexpr size_t cache_scale_bytes(size_t n, bool int8) { return int8 ? kernels::kv_scale_bytes(n * KV, false) : 0; }

struct Layer {
    const float *attn_norm = nullptr, *ffn_norm = nullptr, *bias = nullptr;
    const uint16_t* router = nullptr;
    wg::Call qkv, output, gate_up, down;
    uint16_t *keys = nullptr, *values = nullptr;
    kernels::KvInt8 q8;
    void* key_data() const { return q8.k ? (void*) q8.k : (void*) keys; }
    void* value_data() const { return q8.v ? (void*) q8.v : (void*) values; }
};

constexpr int Block = 7, VerifyRows = Block + 1, Stages = 5, Rank = 256;
struct DraftLayer : Layer {
    wg::Call context;
    float *q_norm = nullptr, *k_norm = nullptr;
};

struct DSpark {
    DraftLayer layers[Stages];
    wg::Call fc, head, markov;
    uint16_t* taps = nullptr;
    core::MappedTable w1;
    float *hidden_norm = nullptr, *norm = nullptr, *confidence = nullptr, *bias = nullptr;
    float *base = nullptr, *features = nullptr;
    float projection[H + Rank], intercept;
    int pending = 0, anchor = 0;
};

constexpr int Window = wg::kRows, AttentionRows = 8;
static_assert(Window <= core::ExpertTier::kMaxRows);
constexpr int MaxPairs = Window * Used;

// Each expert appears once per bank. dst restores token and router slot order.
template<int N> struct Groups {
    static constexpr int Limit = N < Experts ? N : Experts;
    unsigned long long ptr[Limit];
    int32_t start[Limit + 1], dst[N], tok[N], count;
};

struct Staging {
    int32_t ids[MaxPairs], cpu_dst[MaxPairs];
    float x[Window * H];
    alignas(16) float rows[MaxPairs * H];
    Groups<VerifyRows * Used> verify[2];
    Groups<Used> single[2];
    Groups<MaxPairs> batch[2];
};

struct Sizing;
struct StartPlan;

class Model final : public model::LoadedModel {
    friend class Session;
public:
    ~Model() override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return capacity; }
    static StartPlan measure(const model::LoadRequest&, const core::ModelFile&);
    Result plan(const model::LoadRequest&, core::LoadPlan&, Sessions&) override;
    Result attach(const model::LoadRequest&, Sessions&) override;
    const Layer& layer(size_t i) const { return i < Layers ? layers[i] : draft->layers[i - Layers]; }
    int cache_layers() const { return Layers + (draft ? Stages : 0); }
    size_t cache_bytes(size_t n) const { return 2 * cache_layers() * (data_bytes(n) + scale_bytes(n)); }
    std::unique_ptr<DSpark> draft;
    void propose(int anchor, int pos, int n);
    void forward(const int32_t* tokens, int n, int pos, bool head);
    void* take(size_t bytes);
    template<class T> T* alloc(size_t n) { return static_cast<T*>(take(n * sizeof(T))); }

    cudaStream_t stream = nullptr;
    std::unique_ptr<core::ExpertTier> tier;
    int device = 0;
    bool int8_kv = false;
    int cache_format() const { return int8_kv ? 2 : 1; }
    size_t data_bytes(size_t n) const { return cache_data_bytes(n, int8_kv); }
    size_t scale_bytes(size_t n) const { return cache_scale_bytes(n, int8_kv); }
    int capacity = 0;
    int verify_rows = 1;
    float *logits = nullptr, *lp_scratch = nullptr, *lp_out = nullptr;
    int32_t *history = nullptr, *pick = nullptr;
private:
    void allocate_context(const Sizing&);
    Sizing layout(const model::LoadRequest&, const core::ModelFile&, core::LoadPlan*);
    template<int N> void routed(int layer, int n, Groups<N>* plans);
    template<int N> void tiles(int bank, int n, const Groups<N>& plan);
    model::ModelDesc desc_ = description();
    std::vector<void*> owned;
    uint64_t pack_identity = 0;
    int fd = -1;
    std::array<Layer, Layers> layers{};
    wg::Workspace workspace;
    wg::Call head;
    core::MappedTable embedding;
    const float* final_norm = nullptr;
    cudaEvent_t routes_ready = nullptr;
    Staging* host = nullptr;
    Staging* mapped = nullptr;
    Groups<MaxPairs>* groups = nullptr;
    int32_t *input = nullptr, *pos3 = nullptr, *ids = nullptr;
    uint16_t *residual = nullptr, *xh = nullptr, *hidden = nullptr;
    void *act = nullptr, *intermediate = nullptr;
    float *x = nullptr, *qgate = nullptr, *k = nullptr, *v = nullptr, *query = nullptr;
    float *scores = nullptr, *weights = nullptr, *shared = nullptr, *gate = nullptr, *up = nullptr;
};

class Session final : public model::ModelSession {
public:
    explicit Session(Model& model);
    int max_window() const override { return m.verify_rows; }
    bool copy_drafts() const override { return max_window() > 1; }
    Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    Result draft_end(int32_t*, float*, int, int&, const DraftNeed&) override;
    Result decode_window(const model::DecodeRequest&) override;
    Result prefill_chunk(const model::PrefillRequest&) override;
    size_t running_bytes() const override;
    Result running_state(int64_t, bool, core::RunningState&) override;
    Result running_restored(int64_t, const uint8_t*) override;
    size_t cells_bytes(int64_t positions) const override {
        return m.cache_bytes(positions);
    }
    std::vector<CardKv> kv_by_card() const override { return {{m.device, cells_bytes(m.capacity)}}; }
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
    std::string info_words() const override { return core::tier_info_words(tiers, m.int8_kv ? "kv=int8" : "kv=fp16"); }
private:
    Model& m;
    core::ExpertTier* tiers[1];
    core::HeadDraws draws;
    core::HeadRows rows;
    kernels::SamplerParams sampling;
    int valid = 0, row_count = 0;
    int staged_cells = -1;  // A parked prefix awaits its running-state header.
    void reset_prefix(int pos) {
        valid = pos;
        staged_cells = -1;
        rows = {};
        row_count = 0;
        if (m.draft) m.draft->pending = 0;
    }
    Result validate(int64_t pos, const int32_t* tokens, int n) const;
};

}  // namespace basalt::models::minicpm5
