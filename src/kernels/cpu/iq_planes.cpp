// src/kernels/cpu/iq_planes.cpp - which experts can be kept as bit planes and how a copy is laid out (iq_planes.hpp).
// Baseline code: the tier asks before it knows what the CPU can run.
#include "basalt/kernels/cpu/iq_planes.hpp"

#include "basalt/kernels/cpu/expert_layout.hpp"

namespace basalt::kernels::cpu {
namespace {

constexpr int64_t kBlock = 256;   // values in an i-quant block

}  // namespace

bool iq_planes_fits(const NativeFmt& f) {
    // a CPU with VBMI has its own, faster i-quant rows
    static const bool cpu = cpu_avx512_novbmi_ok() && cpu_bmi2_fast_ok() && !cpu_avx512_ok();
    return cpu && iq_plane_block(f.gu_type) > 0 && iq_plane_block(f.d_type) > 0 && f.up_type == f.gu_type && f.n_embd > 0 &&
           f.n_embd % kBlock == 0 && f.n_ffk > 0 && f.n_ffk % kBlock == 0 && f.tail == 0 && f.gate_softcap <= 0.f &&
           f.up_softcap <= 0.f && !f.gelu && f.relu2_cap <= 0.f && !f.down_sectors && !f.sparse_down;
}

IqPlanesLayout iq_planes_layout(const NativeFmt& f) {
    IqPlanesLayout g;
    g.gu_row = iq_plane_block(f.gu_type) * (size_t) (f.n_embd / kBlock);
    g.up_off = g.gu_row * (size_t) f.n_ff;
    g.down_off = 2 * g.up_off;
    g.down_row = iq_plane_block(f.d_type) * (size_t) (f.n_ffk / kBlock);
    g.bytes = (g.down_off + g.down_row * (size_t) f.n_embd + 4095) / 4096 * 4096;
    return g;
}

}  // namespace basalt::kernels::cpu
