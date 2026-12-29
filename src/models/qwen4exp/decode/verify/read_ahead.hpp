#pragma once

#include "basalt/core/weights.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <algorithm>
#include <cstdint>
#include <initializer_list>

namespace basalt::core::verify_detail {

// The weights layer `l` reads, in its order, as far as `room` bytes hold them: what gdn_commit_lazy reads into L2 while
// the layer before it waits for its experts.  The caller sets the experts' fields.
inline basalt::kernels::GdnLazyPf read_ahead_list(const WeightTable& wt, int64_t l, bool qsa, uint64_t room) {
    basalt::kernels::GdnLazyPf pf;
    const LayerView v(wt, l);
    int r = 0;
    auto add = [&](const void* p, uint64_t b) {
        b = std::min(b, room) & ~15ull;
        if (p == nullptr || b == 0 || r == basalt::kernels::kLazyPfRanges) return;
        pf.p[r] = p; pf.n[r++] = b;
        room -= b;
    };
    // a matrix in the form decode reads: a hyper-connection's int8 copy (codes and scales are one range), a projection's
    // native blocks or int8 rows, or the table's own bytes (of an FP8 copy the codes, without its one scale a row)
    auto add_all = [&](std::initializer_list<const char*> names) {
        for (const char* nm : names) {
            const WeightRef* w = v.get(nm);
            basalt::kernels::Hc8View hv;
            if (w == nullptr) continue;
            if (basalt::kernels::hc8_view(w->data, hv)) add(hv.q, hv.bytes);
            else if (w->native_data != nullptr)
                add(w->native_data, basalt::kernels::native_mmvq_weight_bytes(w->native_type, (int) w->ne0, (int) w->ne1));
            else add(w->data, w->bytes);
        }
    };
    add_all({"hc_attn_down.weight", "hc_attn_up.weight", "hc_attn_inject.weight"});
    if (qsa) add_all({"attn_q.weight", "attn_k.weight", "attn_v.weight", "indexer.q_proj.weight",
                      "indexer.k_proj.weight", "attn_output.weight"});
    else add_all({"attn_qkv.weight", "attn_gate.weight", "ssm_out.weight"});
    add_all({"hc_ffn_down.weight", "hc_ffn_up.weight", "hc_ffn_inject.weight", "ffn_gate_inp.weight",
             "ffn_gate_inp_shexp.weight"});
    return pf;
}

}  // namespace basalt::core::verify_detail
