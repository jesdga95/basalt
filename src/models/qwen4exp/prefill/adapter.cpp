// src/models/qwen4exp/prefill/adapter.cpp - a prompt chunk's low-rank steps beside the projections.
#include "run.hpp"
#include "basalt/adapter/bank.hpp"
#include "basalt/kernels/adapter.hpp"

namespace basalt::prefill {
using basalt::models::qwen4exp::Proj;
using basalt::models::qwen4exp::adapter_place;

bool Prefill::Run::Chunk::adapted(int64_t l, Proj at) const {
    return owner.adapter_ >= 0 && g.adapters->host(adapter_place(l, at), owner.adapter_) != nullptr;
}

void Prefill::Run::Chunk::adapt(int64_t l, std::initializer_list<AdStep> places, const uint16_t* x, int64_t in, bool y_f32) {
    if (owner.adapter_ < 0) return;
    namespace ka = basalt::kernels::adapter;
    using basalt::adapter::Num;
    ka::Dest dests[ka::kMaxDests];
    int n_dest = 0, rank = 0;
    for (const AdStep& p : places) {
        const int place = adapter_place(l, p.at);
        const basalt::adapter::Factors* f = g.adapters->host(place, owner.adapter_);
        if (f == nullptr) continue;
        dests[n_dest++] = {g.adapters->slots(place, m.device) + (size_t) owner.adapter_ * g.adapters->stride(), p.y, p.ld,
                           g.adapters->places().list[(size_t) place].out};
        rank = std::max(rank, f->rank);
    }
    if (n_dest > 0) ka::chunk(x, Num::F16, in, (int) in, dests, n_dest, y_f32 ? Num::F32 : Num::BF16, T, {m.ad_z, rank}, m.cs);
}

void Prefill::Run::Chunk::adapt_streams(int64_t l) {
    if (!adapted(l, Proj::Stream)) return;
    using basalt::adapter::Num;
    const int place = adapter_place(l, Proj::Stream);
    const basalt::kernels::adapter::Dest y{g.adapters->slots(place, m.device) + (size_t) owner.adapter_ * g.adapters->stride(), m.R, N, (int) N};
    r_widen(m.Rb, T * D, m.cs);
    basalt::kernels::adapter::chunk(m.R, Num::F32, N, (int) N, &y, 1, Num::F32, T * (D / N), {m.ad_z, g.adapters->rank(place)}, m.cs);
    r_narrow(m.Rb, T * D, m.cs);
}

void Prefill::Run::Chunk::adapt_embedding(int64_t t, int64_t rows) {
    const int place = basalt::models::qwen4exp::embed_place(g);
    if (owner.adapter_ < 0 || g.adapters->host(place, owner.adapter_) == nullptr) return;
    basalt::kernels::adapter::embed_chunk(m.tok_dev + t, basalt::models::qwen4exp::kVocabRows,
                                          {g.adapters->slots(place, m.device) + (size_t) owner.adapter_ * g.adapters->stride(), m.emb + t * N, N, (int) N},
                                          rows, m.cs);
}

bool Prefill::adapted_experts() const {
    if (adapter_ < 0) return false;
    const core::ModelGeometry& g = *impl_->g;
    if (!g.adapters->experts()) return false;
    for (int64_t l = 0; l < g.n_layers; ++l)
        if (g.adapters->host(adapter_place(l, Proj::ExpertDown), adapter_) != nullptr) return true;
    return false;
}

void Prefill::Run::Chunk::adapt_experts(int64_t l, const int32_t* experts, int n, int64_t rows, const int32_t* bounds, const void* h,
                                        basalt::adapter::Num h_num, int64_t h_start, void* down, basalt::adapter::Num down_num,
                                        const float* const* down_scale) {
    if (!expert_steps || !adapted(l, Proj::ExpertDown)) return;
    namespace ka = basalt::kernels::adapter;
    const int place = adapter_place(l, Proj::ExpertDown);
    ka::Factors f;   // by value, as a launch argument: the row the card's table has
    if (!g.adapters->on_card(place, owner.adapter_, m.device, f)) return;
    for (int i0 = 0; i0 < n; i0 += ka::ChunkExperts::kMax) {
        ka::ChunkExperts p;
        p.n = std::min(n - i0, ka::ChunkExperts::kMax);
        p.rows = std::max<int64_t>(1, rows * p.n / n);
        p.h_start = h_start;
        p.bounds = bounds != nullptr ? bounds + i0 : nullptr;
        for (int i = 0; i < p.n; ++i) {
            p.expert[i] = experts[i0 + i];
            p.down_scale[i] = down_scale != nullptr ? down_scale[i0 + i] : nullptr;
        }
        ka::chunk_experts(f, p, h, h_num, (int) FF, down, down_num, (int) N, m.cs);
    }
}

}  // namespace basalt::prefill
