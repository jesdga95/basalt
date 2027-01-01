// Hy4 validates every expert execution path before allocating weights.
#include "models/hy4flash/expert_support.hpp"
#include "models/hy4flash/pack.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include <limits>

namespace basalt::models::hy4flash {

bool expert_prompt_supported(int gate, int up, int down, int64_t width, int64_t ff, std::string& err) {
    namespace mmq = basalt::prefill::mmq;
    if (!mmq::built()) return true;   // the session stays on grouped decode
    const int64_t gate_rows = gate == up ? 2 * ff : ff;
    if (!mmq::fits(gate, gate_rows) || (gate != up && !mmq::fits(up, ff)) || !mmq::fits(down, width)) {
        err = "no prompt MMQ kernels for expert formats and shape";
        return false;
    }
    return true;
}

bool expert_supported(int gate, int up, int down, int64_t width, int64_t ff, uint64_t bytes,
                      bool peer, std::string& err) {
    if (width <= 0 || ff <= 0 || width > std::numeric_limits<int>::max() || ff > kernels::cpu::kNativeMaxFF) {
        err = "invalid expert geometry";
        return false;
    }
    const bool exl3 = is_exl3_type(gate);
    if (gate < 0 || up < 0 || down < 0 || !(exl3 ? up == gate && kernels::exl3_expert_supported(gate, down, width, ff)
               : kernels::native_expert_supported(gate, down, width, ff, up))) {
        err = "no grouped expert kernels for formats and shape";
        return false;
    }
    kernels::cpu::NativeFmt cpu;
    if (!kernels::cpu::native_fmt(gate, down, width, ff, cpu, err, 0.f, up)) return false;
    const auto layout = kernels::native_expert_layout(gate, down, width, ff, 0.f, up);
    if (bytes != layout.bytes || bytes != cpu.bytes) {
        err = "expert blob size " + std::to_string(bytes) + " does not match layout " + std::to_string(layout.bytes);
        return false;
    }
    if (!exl3 && !expert_prompt_supported(gate, up, down, width, ff, err)) return false;
    if (peer && gate != up) {
        err = "mixed gate/up experts do not support peer MMQ sharing; use one GPU or layer split";
        return false;
    }
    return true;
}

}  // namespace basalt::models::hy4flash
