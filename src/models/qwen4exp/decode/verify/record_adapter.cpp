// src/models/qwen4exp/decode/verify/record_adapter.cpp - an adapted window's low-rank steps beside the projections.
#include "common.hpp"
#include "record.hpp"
#include "basalt/adapter/bank.hpp"
#include "basalt/kernels/adapter.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/models/qwen4exp/kernels/gr.hpp"

namespace basalt::core {
using basalt::models::qwen4exp::Proj;
using basalt::models::qwen4exp::adapter_place;

bool Verifier::WindowRecorder::touched_place(int place) const { return adapted && g.adapters->touches(place); }
bool Verifier::WindowRecorder::touched(int64_t l, Proj at) const { return touched_place(adapter_place(l, at)); }
bool Verifier::WindowRecorder::touched_gdn(int64_t l) const {
    return touched(l, Proj::Qkv) || touched(l, Proj::Z) || touched(l, Proj::Alpha) || touched(l, Proj::Beta) || touched(l, Proj::Out);
}

void Verifier::WindowRecorder::steer(int64_t l, bool write) {
    if (kernels::cvec().covers(l)) {
        kernels::cvec_apply(Rt(0), l, T, HC * N, write ? v_.bo_ : nullptr, write ? N : 0, write ? v_.inj2_ : nullptr, write ? HC : 0, write, cs);
        return;
    }
    const int place = adapter_place(l, Proj::Stream);
    if (!touched_place(place)) return;
    if (write) kernels::gr_write_rows(Rt(0), v_.bo_, v_.inj2_, T, gs, cs);
    const kernels::adapter::Dest streams{g.adapters->slots(place, v_.device_), Rt(0), N, (int) N};
    kernels::adapter::window(Rt(0), basalt::adapter::Num::F32, N, (int) N, &streams, 1, basalt::adapter::Num::F32, (int) (T * HC),
                             {v_.ad_, (int) HC, g.adapters->stride()}, {v_.ad_z_[kAdMain], g.adapters->rank(place)}, cs);
}

void Verifier::WindowRecorder::adapt_embedding() {
    const int place = models::qwen4exp::embed_place(g);
    if (!touched_place(place)) return;
    kernels::adapter::embed_window(v_.tok_, models::qwen4exp::kVocabRows, {g.adapters->slots(place, v_.device_), v_.emb_, N, (int) N}, T,
                                   {v_.ad_, 1, g.adapters->stride()}, cs);
}

void Verifier::WindowRecorder::adapt_head() {
    const int place = models::qwen4exp::head_place(g);
    if (!touched_place(place)) return;
    const kernels::adapter::Dest logits{g.adapters->slots(place, v_.device_), v_.head_logits_, v_.n_vocab_, models::qwen4exp::kVocabRows};
    kernels::adapter::window(v_.head_mixed_, basalt::adapter::Num::F32, N, (int) N, &logits, 1, basalt::adapter::Num::F32, T,
                             {v_.ad_, 1, g.adapters->stride()}, {v_.ad_z_[kAdMain], g.adapters->rank(place)}, cs);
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

void Verifier::WindowRecorder::adapt_experts(int64_t l, int tile, const kernels::NativeExpertLayout& L, const int32_t* start,
                                             const int32_t* groups, const int32_t* dst, void* scratch, float* down) {
    if (!touched(l, Proj::ExpertDown)) return;
    using basalt::adapter::Num;
    kernels::adapter::WindowExperts p;
    p.start = start; p.groups = groups; p.dst = dst; p.ids = v_.ids_;
    p.pairs = T * (int) K; p.used = (int) K; p.experts = (int) NE;
    const void* h = tile != 0 ? scratch : kernels::native_expert_hidden(L, scratch, (int64_t) T * K, cs);
    kernels::adapter::window_experts(g.adapters->slots(adapter_place(l, Proj::ExpertDown), v_.device_), {v_.ad_, 1, g.adapters->stride()}, p,
                                     h, tile == 0 ? Num::F32 : tile == 46 ? Num::BF16 : Num::F16, tile != 0, (int) L.n_ff, down, (int) N, cs);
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
