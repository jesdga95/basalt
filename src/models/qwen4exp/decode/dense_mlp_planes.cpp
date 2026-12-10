// src/models/qwen4exp/decode/dense_mlp_planes.cpp - see dense_mlp_planes.hpp.
#include "basalt/models/qwen4exp/decode/dense_mlp_planes.hpp"

#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/prefill/fp4_dense.hpp"

#include <algorithm>

namespace basalt::core {
namespace {
namespace wg = basalt::kernels::wgemm;
constexpr int kTypeNvfp4Planes = 45;   // NVFP4_PLANES (nvfp4_planes.hpp)

wg::Call gate_up(const DenseMlpPlanes& w) {
    wg::Call c;
    c.fmt = wg::Format::Nvfp4;
    c.K = w.n_embd;
    c.n = 2;
    c.epi = wg::Epilogue::SwiGLU;
    c.m[0] = {w.gate, w.n_ff, w.s_gate, nullptr, w.n_ff};
    c.m[1] = {w.up, w.n_ff, w.s_up, nullptr, w.n_ff};
    return c;
}
wg::Call down(const DenseMlpPlanes& w, float* out) {
    wg::Call c;
    c.fmt = wg::Format::Nvfp4;
    c.K = w.n_ff;
    c.m[0] = {w.down, w.n_embd, w.s_down, out, w.n_embd};
    return c;
}
}  // namespace

bool dense_mlp_planes(const LayerView& v, int64_t n_embd, int64_t n_ff, DenseMlpPlanes& out, std::string& err) {
    namespace nvfp4p = basalt::kernels::nvfp4p;
    const WeightRef *g = v.get("ffn_gate.weight"), *u = v.get("ffn_up.weight"), *d = v.get("ffn_down.weight");
    if (!g || !u || !d || g->native_type != kTypeNvfp4Planes) return false;
    if (u->native_type != kTypeNvfp4Planes || d->native_type != kTypeNvfp4Planes) {
        err = v.name("ffn_gate.weight") + ": the MLP's matrices are not all NVFP4 planes";
        return false;
    }
    const WeightRef *sg = v.get("ffn_gate.scale"), *su = v.get("ffn_up.scale"), *sd = v.get("ffn_down.scale");
    for (const WeightRef* s : {sg, su, sd})
        if (s == nullptr || s->data == nullptr || s->elements != 1 || s->kind != WeightKind::F32) {
            err = v.name("ffn_gate.scale") + ": an NVFP4 planes matrix needs its FP32 scale (`.scale`, one value)";
            return false;
        }
    if (g->ne0 != n_embd || g->ne1 != n_ff || u->ne0 != n_embd || u->ne1 != n_ff || d->ne0 != n_ff || d->ne1 != n_embd ||
        !nvfp4p::fits(n_ff, n_embd) || !nvfp4p::fits(n_embd, n_ff) || n_embd % 256 || n_ff % 256) {
        err = v.name("ffn_gate.weight") + ": the MLP's planes are not [n_ff][n_embd] and [n_embd][n_ff] in whole tiles";
        return false;
    }
    out.gate = (const uint8_t*) g->native_data;
    out.up = (const uint8_t*) u->native_data;
    out.down = (const uint8_t*) d->native_data;
    out.s_gate = (const float*) sg->data;
    out.s_up = (const float*) su->data;
    out.s_down = (const float*) sd->data;
    out.n_embd = n_embd;
    out.n_ff = n_ff;
    return true;
}

DenseMlpWindowNeed dense_mlp_window_need(int64_t n_embd, int64_t n_ff, int max_rows) {
    DenseMlpPlanes w;
    w.n_embd = n_embd;
    w.n_ff = n_ff;
    const std::size_t groups = (std::size_t) std::max(1, (max_rows + wg::kRows - 1) / wg::kRows);
    DenseMlpWindowNeed n;
    n.act_bytes = groups * wg::act_bytes(n_embd);
    n.h16_bytes = groups * wg::act_bytes(n_ff);
    for (const wg::Call& c : {gate_up(w), down(w, nullptr)}) {
        std::size_t p = 0, t = 0;
        wg::workspace_need(c, p, t);
        n.partial_floats = std::max(n.partial_floats, groups * p);
        n.tickets = std::max(n.tickets, groups * t);
    }
    return n;
}

void dense_mlp_window(const DenseMlpPlanes& w, const float* x, int T, float* out, const DenseMlpWindowBuffers& b,
                      void* stream) {
    wg::pack(x, w.n_embd, w.n_embd, T, b.act, stream);
    wg::Call gu = gate_up(w);
    gu.act_out = b.h16;
    wg::gemm(gu, b.act, T, b.ws, stream);
    wg::gemm(down(w, out), b.h16, T, b.ws, stream);
}

std::size_t dense_mlp_chunk_act_bytes(int64_t n_embd, int64_t n_ff, int64_t tokens) {
    return basalt::prefill::fp4_dense::act_bytes(tokens, std::max(n_embd, n_ff));
}

void dense_mlp_chunk(const DenseMlpPlanes& w, const float* x, int64_t T, uint16_t* out, void* act, float* gs,
                     uint16_t* h16, float* hmax, void* stream) {
    namespace f4 = basalt::prefill::fp4_dense;
    f4::quantize(x, T, w.n_embd, w.n_embd, act, gs, stream);
    f4::swiglu(w.gate, w.up, w.s_gate, w.s_up, w.n_ff, w.n_embd, act, gs, T, h16, w.n_ff, stream, hmax);
    f4::quantize_amax(h16, hmax, T, w.n_ff, w.n_ff, act, gs, stream);
    f4::product_bf16(w.down, w.s_down, w.n_embd, w.n_ff, act, gs, T, out, w.n_embd, stream);
}

}  // namespace basalt::core
