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

}  // namespace basalt::prefill
