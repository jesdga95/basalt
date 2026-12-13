// src/models/qwen4exp/loop/hooks.cpp - Qwen4's hooks into the shared looped adapter.  See
// include/basalt/models/qwen4exp/loop_hooks.hpp.
#include "basalt/models/qwen4exp/loop_hooks.hpp"

#include "basalt/model/loop/checkpoint.hpp"
#include "basalt/model/loop/schedule.hpp"

#include <cstdio>
#include <utility>

namespace basalt::core {
namespace {

int64_t gdn_ordinal(const ModelGeometry& g, int64_t l) { return l - l / g.qsa_interval; }
int64_t qsa_ordinal(const ModelGeometry& g, int64_t l) { return l / g.qsa_interval; }
int64_t core_qsa(const ModelGeometry& g, const model::loop::Config& c) {
    return qsa_ordinal(g, c.core_le) - qsa_ordinal(g, c.core_lb);
}

}  // namespace

model::loop::ModelSpec loop_model_spec(const ModelGeometry& g) {
    model::loop::ModelSpec s;
    s.n_layers = g.n_layers;
    s.n_embd = g.n_embd;
    s.hc = g.hc;
    s.min_core_lb = 2;
    s.max_core_le = g.n_layers - 1;
    const int64_t N = g.n_embd;
    const int64_t in_of[kLoopTargets] = {N, N, N, N, g.ssm_value_dim, N, N, N, g.n_head * g.head_dim, N, N, N, g.n_ff};
    const int64_t out_of[kLoopTargets] = {g.ssm_conv_channels, g.ssm_value_dim, g.ssm_v_heads, g.ssm_v_heads, N,
                                          g.n_head * g.head_dim * 2, g.n_head_kv * g.head_dim, g.n_head_kv * g.head_dim,
                                          N, g.n_expert, g.n_ff, g.n_ff, N};
    for (int k = 0; k < kLoopTargets; ++k) s.targets.push_back({kLoopTargetNames[k], in_of[k], out_of[k]});
    s.target_at = [g](int64_t layer, int t) {
        const bool qsa = is_qsa_layer(g, layer);
        return !(loop_target_qsa(t) && !qsa) && !(loop_target_gdn(t) && qsa);
    };
    // nonzero so the prompt route's staged out-projection LoRA is applied (qsa.cpp:321);
    // without it layout sized the region but never stored the flag and the o delta was skipped
    s.nonzero_lora = true;
    return s;
}

bool loop_runs(const LoopAdapter* a, int64_t lb, int64_t le) {
    return a != nullptr && model::loop::runs(a->config(), lb, le);
}

int64_t loop_extra_gdn(const ModelGeometry& g, const model::loop::Config& c, int64_t lb, int64_t le) {
    if (!model::loop::runs(c, lb, le) || c.cache_1x) return 0;
    return (c.passes - 1) * (c.core_len() - core_qsa(g, c));
}

int64_t loop_extra_qsa(const ModelGeometry& g, const model::loop::Config& c, int64_t lb, int64_t le) {
    if (!model::loop::runs(c, lb, le) || c.cache_1x) return 0;
    return (c.passes - 1) * core_qsa(g, c);
}

int64_t loop_extra_gdn(const ModelGeometry& g, const LoopAdapter* a, int64_t lb, int64_t le) {
    return a != nullptr ? loop_extra_gdn(g, a->config(), lb, le) : 0;
}

int64_t loop_extra_qsa(const ModelGeometry& g, const LoopAdapter* a, int64_t lb, int64_t le) {
    return a != nullptr ? loop_extra_qsa(g, a->config(), lb, le) : 0;
}

std::vector<LoopStep> loop_steps(const ModelGeometry& g, const LoopAdapter* a, int64_t lb, int64_t le, bool with_gate) {
    const model::loop::Config off;
    const model::loop::Config& c = a != nullptr ? a->config() : off;
    const std::vector<model::loop::Visit> visits = model::loop::schedule(c, lb, le);
    const int64_t cq = c.on() ? core_qsa(g, c) : 0, cg = c.core_len() - cq;
    // the extra slots follow the stage's own base ones (a stage's carve is its range's slots, then its extras)
    const int64_t end = le < 0 || le > g.n_layers ? g.n_layers : le;
    const int64_t g_end = gdn_ordinal(g, end), q_end = qsa_ordinal(g, end);
    const int64_t CL = c.core_len();
    const bool gate = c.on() && c.adaptive && with_gate;
    const bool cache = c.on() && c.cache_1x;
    std::vector<LoopStep> steps;
    steps.reserve(visits.size());
    for (const model::loop::Visit& v : visits) {
        LoopStep s;
        static_cast<model::loop::Visit&>(s) = v;
        const bool qsa = is_qsa_layer(g, v.layer);
        if (v.pass == 0 || cache) {
            if (qsa) s.qsa_slot = qsa_ordinal(g, v.layer);
            else s.gdn_slot = gdn_ordinal(g, v.layer);
        } else if (qsa) {
            s.qsa_slot = q_end + (v.pass - 1) * cq + (qsa_ordinal(g, v.layer) - qsa_ordinal(g, c.core_lb));
        } else {
            s.gdn_slot = g_end + (v.pass - 1) * cg + (gdn_ordinal(g, v.layer) - gdn_ordinal(g, c.core_lb));
        }
        if (c.on() && v.core >= 0) {
            const bool first = v.core == 0, last = v.core == CL - 1;
            if (gate) {
                if (v.pass == 0 && last) s.gate_save_p0 = true;
                if (v.pass == 1 && v.pass != c.passes - 1 && last) s.gate_save_p1 = true;
                if (v.pass == c.passes - 1 && last) {
                    s.gate_select = true;
                    s.materialize = true;   // R whole: the per-token pick reads and writes FP32 rows
                }
            }
            if (cache) {
                if (v.pass == 0 && first) s.state_save_pre = true;
                if (v.pass == 0 && last) s.state_save_post = true;
                if (v.pass >= 1 && first) s.state_restore_pre = true;
                if (v.pass == c.passes - 1 && last) s.state_restore_post = true;
            }
        }
        steps.push_back(s);
    }
    return steps;
}

bool loop_checkpoint_read(const std::string& path, int passes, const ModelGeometry& g, model::loop::Checkpoint& ck,
                          std::string& err) {
    return model::loop::read_checkpoint(path, passes, loop_model_spec(g), ck, err);
}

int loop_device(const model::loop::Config& c, const std::vector<int64_t>& split_at, const std::vector<int>& split_devs,
                int64_t n_layers) {
    std::vector<int> first{0};
    for (const int64_t k : split_at) first.push_back((int) k);
    const int s = model::loop::core_stage(c, first, n_layers);
    return s > 0 && (size_t) s <= split_devs.size() ? split_devs[(size_t) s - 1] : -1;
}

bool loop_adapter_upload(const model::loop::Checkpoint& ck, LoopAdapter& a, std::string& summary, std::string& err) {
    if (!a.upload(ck, err)) return false;
    summary = ck.summary();
    if (a.on()) {
        char mib[48];
        std::snprintf(mib, sizeof mib, ", %.0f MiB", (double) a.bytes() / (1 << 20));
        summary += mib;
    }
    return true;
}

}  // namespace basalt::core
