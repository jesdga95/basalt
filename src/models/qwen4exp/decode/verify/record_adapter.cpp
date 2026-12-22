// src/models/qwen4exp/decode/verify/record_adapter.cpp - an adapted window's low-rank steps beside the projections.
#include "common.hpp"
#include "record.hpp"
#include "basalt/adapter/bank.hpp"
#include "basalt/kernels/adapter.hpp"

namespace basalt::core {
using basalt::models::qwen4exp::Proj;
using basalt::models::qwen4exp::adapter_place;

bool Verifier::WindowRecorder::touched(int64_t l, Proj at) const {
    return adapted && g.adapters->touches(adapter_place(l, at));
}

void Verifier::WindowRecorder::adapt(int64_t l, std::initializer_list<AdStep> places, const float* x, int64_t in, int region,
                                     cudaStream_t on, int t0, int rows) {
    if (!adapted) return;
    namespace ka = basalt::kernels::adapter;
    ka::Dest dests[ka::kMaxDests];
    int n = 0, rank = 0;
    for (const AdStep& p : places) {
        if (!touched(l, p.at)) continue;
        const int place = adapter_place(l, p.at);
        dests[n++] = {g.adapters->slots(place, v_.device_), p.y + (size_t) t0 * p.ld, p.ld, g.adapters->places().list[(size_t) place].out};
        rank = std::max(rank, g.adapters->rank(place));
    }
    if (n == 0) return;
    ka::window(x + (size_t) t0 * in, basalt::adapter::Num::F32, in, (int) in, dests, n, basalt::adapter::Num::F32, rows > 0 ? rows : T,
               {v_.ad_ + t0, 1, g.adapters->stride()}, {v_.ad_z_[region], rank}, on);
}

void Verifier::WindowRecorder::adapt_shared(AdShared& step, kernels::NativeSharedWeights& nw) {
    const bool down = touched(step.l, Proj::Down);
    if (!down && !touched(step.l, Proj::Gate) && !touched(step.l, Proj::Up)) return;
    nw.step = [](void* ctx, int stage, int t0, int n) {
        const AdShared& s = *static_cast<const AdShared*>(ctx);
        const int64_t F = s.r->g.ffn_width(), N = s.r->N;
        if (stage == 0) s.r->adapt(s.l, {{Proj::Gate, s.gate, F}, {Proj::Up, s.up, F}}, s.x, N, kAdShared, s.on, t0, n);
        else s.r->adapt(s.l, {{Proj::Down, s.out, N}}, s.up, F, kAdShared, s.on, t0, n);
    };
    nw.step_ctx = &step;
    nw.step_down = down;
}

}  // namespace basalt::core
