#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/decode/expert_dispatch.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

namespace cpu = basalt::kernels::cpu;
namespace core = basalt::core;

struct OneExpert : core::ExpertSource {
    std::vector<uint8_t> bytes;
    const uint8_t* blob(int64_t layer, int64_t expert) override {
        return layer == 0 && expert == 0 ? bytes.data() : nullptr;
    }
    // First Q8_0 block in this row: fp16 scale 1, first weight 1, all others zero.
    void select_first(size_t off) {
        bytes[off + 1] = 0x3c;
        bytes[off + 2] = 1;
    }
};

int main() {
    constexpr int width = 2048, ff = 32, q8 = 8, tokens = 2, k = 2, rows = tokens * k;
    constexpr int old_width = 2560, guard = 16;
    constexpr float canary = -999.f;
    cpu::NativeFmt fmt;
    std::string err;
    if (!cpu::native_fmt(q8, q8, width, ff, fmt, err) ||
        !cpu::expert_layout_load_text("0 8 8 0 " + std::to_string(fmt.bytes), 1, 1, err, width, ff)) {
        std::fprintf(stderr, "layout: %s\n", err.c_str());
        return 1;
    }
    OneExpert src;
    src.bytes.resize(fmt.bytes);
    src.select_first(0);
    src.select_first(fmt.up_off);
    for (int col = 0; col < width; ++col) src.select_first(fmt.down_off + col * fmt.d_row);

    // Pad both allocations so a regression to the larger stride fails deterministically in bounds.
    std::vector<float> x(tokens * old_width, 0.f), out(guard + rows * old_width + guard, canary);
    x[0] = 1.f;
    x[width] = 2.f;
    const int32_t ids[rows] = {-1, 0, 0, -1}, kinds[rows] = {-1, -1, -1, -1};
    core::GpuPlanSink plan{};
    plan.ext_kind = kinds;
    cpu::ExpertPool pool(1);
    core::ExpertDispatch d;
    d.n_expert = 1;
    d.src = &src;
    d.pool = &pool;
    d.plan = &plan;
    core::expert_pool_dispatch_multi(d, x.data(), ids, tokens, k, out.data() + guard);
    if (d.failed) {
        std::fprintf(stderr, "dispatch: %s\n", d.fail);
        return 1;
    }
    for (int i = 0; i < (int) out.size(); ++i) {
        float expected = canary, tolerance = 0.f;
        if (i >= guard && i < guard + rows * width) {
            const int row = (i - guard) / width;
            const float a = x[(row / k) * width];
            // Every down row selects the sole nonzero SwiGLU component. Allow Q8 scale rounding.
            expected = ids[row] < 0 ? 0.f : a * a / (1.f + std::exp(-a));
            tolerance = ids[row] < 0 ? 0.f : 0.005f;
        }
        if (!(std::abs(out[i] - expected) <= tolerance)) {
            std::fprintf(stderr, "out[%d]: got %g, expected %g\n", i - guard, out[i], expected);
            return 1;
        }
    }
    return 0;
}
