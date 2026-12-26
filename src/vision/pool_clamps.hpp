// src/vision/pool_clamps.hpp - the activation clamps of a pooled tower's clipped linears, from the projector file's F32 scalars.
#pragma once

#include <cmath>
#include <string>

#include "basalt/vision/mmproj.hpp"
#include "vision_kernels.cuh"

namespace basalt::vision {

/// One layer's clamps; infinite bounds (the default) where its linears are not clipped.
struct PoolClamps {
    ClampRange qkv_in, q_out, k_out, v_out, o_in, o_out, ffn_in, gate_out, up_out, down_in, down_out;
};

/// The `.input_min/.input_max/.output_min/.output_max` scalars of the linear `base`; `present` is false when it has none.
inline bool read_clamp(const Mmproj& m, const std::string& base, ClampRange& in, ClampRange& out, bool& present, std::string& err) {
    const TensorRef* const t[4] = {m.find(base + ".input_min"), m.find(base + ".input_max"), m.find(base + ".output_min"),
                                   m.find(base + ".output_max")};
    int count = 0;
    for (const TensorRef* r : t) count += r != nullptr;
    present = count == 4;
    if (count == 0) return true;
    if (count != 4) { err = "incomplete clamp scalars for " + base; return false; }
    float v[4];
    for (int i = 0; i < 4; ++i) {
        if (t[i]->type != 0 || t[i]->elems() != 1) { err = "invalid clamp scalar " + t[i]->name; return false; }
        v[i] = *(const float*) t[i]->data;
    }
    const auto valid = [](float lo, float hi) { return std::isfinite(lo) && std::isfinite(hi) && lo <= hi; };
    if (!valid(v[0], v[1]) || !valid(v[2], v[3])) { err = "invalid clamp range for " + base; return false; }
    in = {v[0], v[1]};
    out = {v[2], v[3]};
    return true;
}

/// The clamps of the layer whose tensors start with `p`: every linear has them or none does, and the linears computed as one
/// product (q, k and v; the gate and up) share their input range.
inline bool read_pool_clamps(const Mmproj& m, const std::string& p, PoolClamps& c, std::string& err) {
    ClampRange q, k, v, gate, up;
    struct Linear { const char* name; ClampRange* in; ClampRange* out; };
    const Linear linears[] = {{"attn_q", &q, &c.q_out},
                              {"attn_k", &k, &c.k_out},
                              {"attn_v", &v, &c.v_out},
                              {"attn_out", &c.o_in, &c.o_out},
                              {"ffn_gate", &gate, &c.gate_out},
                              {"ffn_up", &up, &c.up_out},
                              {"ffn_down", &c.down_in, &c.down_out}};
    int count = 0;
    for (const Linear& l : linears) {
        bool present = false;
        if (!read_clamp(m, p + l.name, *l.in, *l.out, present, err)) return false;
        count += present;
    }
    if (count == 0) return true;
    if (count != 7) { err = "partial clamp set in " + p; return false; }
    const auto same = [](ClampRange a, ClampRange b) { return a.lo == b.lo && a.hi == b.hi; };
    if (!same(q, k) || !same(q, v)) { err = "mismatched q/k/v input clamps in " + p; return false; }
    if (!same(gate, up)) { err = "mismatched gate/up input clamps in " + p; return false; }
    c.qkv_in = q;
    c.ffn_in = gate;
    return true;
}

}  // namespace basalt::vision
