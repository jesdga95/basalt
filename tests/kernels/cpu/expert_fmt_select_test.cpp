// tests/kernels/cpu/expert_fmt_select_test.cpp - cpu_expert_fmt (basalt/core/expert_fmt_select.hpp): a v8 mixed-rate
// layer's expert takes its own NativeFmt entry, a uniform layer (or an unpopulated per-expert table) takes the layer's
// format. No device, no CUDA headers.
#include "basalt/core/expert_fmt_select.hpp"

#include <cstdio>
#include <vector>

namespace cpu = basalt::kernels::cpu;
using basalt::core::cpu_expert_fmt;

int main() {
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
        failures += ok ? 0 : 1;
    };
    constexpr int kLayers = 2, kNExpert = 4;
    std::vector<cpu::NativeFmt> layer_fmt((size_t) kLayers);
    layer_fmt[0].gu_type = 100, layer_fmt[0].d_type = 101;
    layer_fmt[1].gu_type = 110, layer_fmt[1].d_type = 111;
    // v8: one table entry per (layer, expert); a uniform layer's slots stay `{}` (expert_tier.cpp:633). Layer 0 is
    // uniform here, so its slot 0 carries a decoy format that must never be selected for it.
    std::vector<cpu::NativeFmt> per_expert_fmt((size_t) kLayers * kNExpert);
    per_expert_fmt[0 * kNExpert + 0].gu_type = 999;
    for (int e = 0; e < kNExpert; ++e) {
        per_expert_fmt[(size_t) (1 * kNExpert + e)].gu_type = 200 + e;
        per_expert_fmt[(size_t) (1 * kNExpert + e)].d_type = 300 + e;
    }
    bool own = true;
    for (int e = 0; e < kNExpert; ++e) {
        const cpu::NativeFmt& f = cpu_expert_fmt(layer_fmt, per_expert_fmt, kNExpert, 1, e, /*per_expert=*/true);
        own = own && &f == &per_expert_fmt[(size_t) (1 * kNExpert + e)] && f.gu_type == 200 + e && f.d_type == 300 + e;
    }
    check(own, "per-expert layer, per_expert=true: each expert's own entry, by pointer and by type");
    bool distinct = true;
    for (int e = 1; e < kNExpert; ++e)
        distinct = distinct && cpu_expert_fmt(layer_fmt, per_expert_fmt, kNExpert, 1, e, true).gu_type !=
                                    cpu_expert_fmt(layer_fmt, per_expert_fmt, kNExpert, 1, 0, true).gu_type;
    check(distinct, "per-expert layer: the four entries carry distinct formats");
    bool uniform = true;
    for (int e = 0; e < kNExpert; ++e) {
        const cpu::NativeFmt& f = cpu_expert_fmt(layer_fmt, per_expert_fmt, kNExpert, 0, e, /*per_expert=*/false);
        uniform = uniform && &f == &layer_fmt[0] && f.gu_type == 100 && f.d_type == 101;
    }
    check(uniform, "uniform layer, per_expert=false: the layer's entry, by pointer, despite the populated table");
    const std::vector<cpu::NativeFmt> empty;
    const cpu::NativeFmt& e0 = cpu_expert_fmt(layer_fmt, empty, kNExpert, 1, 2, /*per_expert=*/true);
    check(&e0 == &layer_fmt[1] && e0.gu_type == 110, "empty per-expert table, per_expert=true: the layer's entry");
    const cpu::NativeFmt& e1 = cpu_expert_fmt(layer_fmt, per_expert_fmt, kNExpert, 1, 2, /*per_expert=*/false);
    check(&e1 == &layer_fmt[1] && e1.gu_type == 110, "per_expert=false with a populated table: the layer's entry");
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}