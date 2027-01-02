// src/models/qwen4exp/decode/verify/record_adapter.cpp - an adapted window's low-rank steps beside the projections.
#include "common.hpp"
#include "record.hpp"
#include "basalt/adapter/apply.hpp"
#include "basalt/kernels/adapter.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/pdl.hpp"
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
    const int place = adapter_place(l, Proj::Stream);
    if (!touched_place(place)) return;
    if (write) kernels::gr_write_rows(Rt(0), v_.bo_, v_.inj2_, T, gs, cs);
    const basalt::adapter::Step streams{place, Rt(0), N};
    basalt::adapter::window(*g.adapters, v_.device_, {&streams, 1}, Rt(0), basalt::adapter::Num::F32, basalt::adapter::Num::F32, (int) (T * HC),
                            v_.ad_, v_.ad_z_[kAdMain], cs, (int) HC);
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
    using basalt::adapter::Num;
    std::vector<basalt::adapter::Step> steps;
    for (const AdStep& p : places) steps.push_back({adapter_place(l, p.at), p.y + (size_t) t0 * p.ld, p.ld});
    basalt::adapter::window(*g.adapters, v_.device_, steps, x + (size_t) t0 * in, Num::F32, Num::F32, rows > 0 ? rows : T, v_.ad_ + t0,
                            v_.ad_z_[region], on);
}

void Verifier::WindowRecorder::adapt_experts(int64_t l, int tile, const kernels::NativeExpertLayout& L, const int32_t* start,
                                             const int32_t* groups, const int32_t* dst, void* scratch, float* down,
                                             const unsigned long long* grp_ptr) {
    if (!touched(l, Proj::ExpertDown)) return;
    using basalt::adapter::Num;
    kernels::adapter::WindowExperts p;
    p.start = start; p.groups = groups; p.dst = dst; p.ids = v_.ids_;
    p.pairs = T * (int) K; p.used = (int) K; p.experts = (int) NE;
    const bool exl3 = tile == 0 && (kernels::cpu::exl3_supported(L.gu_type) || kernels::cpu::stq_pair_supported(L.gu_type));
    const void* h = tile != 0 ? scratch
                              : exl3 ? kernels::exl3_expert_hidden(L, grp_ptr, start, groups, (int64_t) T * K, scratch, cs,
                                                                   L.swiglu_limit, L.gate_softcap, L.up_softcap)
                                     : kernels::native_expert_hidden(L, scratch, (int64_t) T * K, cs);
    kernels::adapter::window_experts(g.adapters->slots(adapter_place(l, Proj::ExpertDown), v_.device_), {v_.ad_, 1, g.adapters->stride()}, p,
                                     h, tile == 0 ? Num::F32 : tile == 46 ? Num::BF16 : Num::F16, tile != 0, (int) L.n_ff, down, (int) N,
                                     cs, g.adapters->rank(adapter_place(l, Proj::ExpertDown)));
}

void Verifier::WindowRecorder::adapt_experts_v8_dev(int64_t l, int64_t n_embd, int64_t n_ff,
                                                    const kernels::Exl3ExpertDesc* descs,
                                                    const unsigned long long* grp_ptr, const int32_t* start,
                                                    const int32_t* groups, const int32_t* dst, void* scratch,
                                                    float* down) {
    if (!touched(l, Proj::ExpertDown)) return;
    using basalt::adapter::Num;
    kernels::PdlScope plain(false);
    const float* h = kernels::exl3_expert_hidden_v8_dev(n_embd, n_ff, descs, v_.ids_, grp_ptr, start, groups, dst,
                                                        (int64_t) T * K, scratch, cs);
    kernels::adapter::WindowExperts p;
    p.start = start; p.groups = groups; p.dst = dst; p.ids = v_.ids_;
    p.pairs = T * (int) K; p.used = (int) K; p.experts = (int) NE;
    kernels::adapter::window_experts(g.adapters->slots(adapter_place(l, Proj::ExpertDown), v_.device_),
                                     {v_.ad_, 1, g.adapters->stride()}, p, h, Num::F32, false, (int) n_ff, down,
                                     (int) N, cs, g.adapters->rank(adapter_place(l, Proj::ExpertDown)));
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
