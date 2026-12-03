// tests/models/qwen4exp/meta_test.cpp - the geometry a pack's metadata states: the two built shapes, what is refused, and the
// router, GDN gate and per-layer-embedding knobs (host only, no pack file).
#include "models/qwen4exp/meta.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"

#include <cstdio>
#include <map>
#include <string>

using namespace basalt;
using namespace basalt::models::qwen4exp;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

struct Meta {
    std::map<std::string, MetaValue> m;
    const MetaValue* get(const char* k) const {
        const auto it = m.find(k);
        return it == m.end() ? nullptr : &it->second;
    }
    Meta& u(const char* k, uint64_t v) {
        MetaValue x;
        x.u = v;
        m[k] = x;
        return *this;
    }
    Meta& str(const char* k, const char* v) {
        MetaValue x;
        x.type = MetaType::STRING;
        x.s = v;
        m[k] = x;
        return *this;
    }
    Meta& arr(const char* k, std::initializer_list<uint64_t> vs) {
        MetaValue x;
        x.type = MetaType::ARRAY;
        for (uint64_t v : vs) {
            MetaValue e;
            e.u = v;
            x.items.push_back(e);
        }
        m[k] = x;
        return *this;
    }
};

static Meta flash() {
    Meta m;
    m.u("qwen4exp.block_count", 48).u("qwen4exp.embedding_length", 2560).u("qwen4exp.attention.head_count", 24)
        .u("qwen4exp.ssm.time_step_rank", 48).u("qwen4exp.attention.indexer.key_length", 128)
        .u("qwen4exp.expert_feed_forward_length", 640).u("qwen4exp.expert_shared_feed_forward_length", 640)
        .u("qwen4exp.expert_count", 512);
    return m;
}
static Meta moe() {
    Meta m;
    m.u("qwen4exp.block_count", 40).u("qwen4exp.embedding_length", 2048).u("qwen4exp.attention.head_count", 16)
        .u("qwen4exp.ssm.time_step_rank", 32).u("qwen4exp.attention.indexer.key_length", 256)
        .u("qwen4exp.expert_feed_forward_length", 512).u("qwen4exp.expert_shared_feed_forward_length", 512)
        .u("qwen4exp.expert_count", 512);
    return m;
}

int main() {
    core::ModelGeometry g;
    std::string r = geometry_from_meta(flash(), g);
    check(r.empty() && shape_of(g) == &kFlash, "Flash-Next's widths are the flash shape");
    check(g.n_embd == 2560 && g.ssm_conv_channels == 10240 && g.ssm_value_dim == 6144, "Flash-Next's derived widths");
    check(g.norm_topk && !g.gdn_gate_silu && g.ple_layer == 1 && g.ple_dim == 160, "a pack that names no knob is Flash-Next's");

    r = geometry_from_meta(moe(), g);
    check(r.empty() && shape_of(g) == &kMoe, "Qwen4-MoE's widths are the moe shape");
    check(g.ssm_conv_channels == 8192 && g.ssm_value_dim == 4096 && g.n_layers == 40, "Qwen4-MoE's derived widths");

    Meta mixed = moe();
    mixed.u("qwen4exp.expert_feed_forward_length", 640);
    r = geometry_from_meta(mixed, g);
    check(!r.empty() && r.find("neither Flash-Next's") != std::string::npos, "a mix of the two shapes is refused");

    Meta other = flash();
    other.u("qwen4exp.embedding_length", 4096);
    check(!geometry_from_meta(other, g).empty(), "an unbuilt width is refused");

    Meta knobs = moe();
    knobs.str("qwen4exp.ssm.output_gate_activation", "silu");
    knobs.u("qwen4exp.expert_weights_norm", 0);
    r = geometry_from_meta(knobs, g);
    check(r.empty() && g.gdn_gate_silu && !g.norm_topk, "the silu gate and unnormalised router weights are read");
    knobs.str("qwen4exp.ssm.output_gate_activation", "gelu");
    check(!geometry_from_meta(knobs, g).empty(), "an unknown gate activation is refused");

    Meta ple = flash();
    ple.arr("qwen4exp.ple.layers", {1}).u("qwen4exp.embedding_length_per_layer_input", 160).u("qwen4exp.ple.eos_token_id", 7);
    r = geometry_from_meta(ple, g);
    check(r.empty() && g.ple_layer == 1 && g.ple_dim == 160 && g.ple_eos == 7, "Flash-Next's PLE: layer, row width and end id from the pack");
    Meta ple2 = flash();
    ple2.arr("qwen4exp.ple.layers", {1, 2});
    check(!geometry_from_meta(ple2, g).empty(), "several PLE layers are refused");
    Meta ple3 = moe();
    ple3.arr("qwen4exp.ple.layers", {1}).u("qwen4exp.embedding_length_per_layer_input", 128);
    check(!geometry_from_meta(ple3, g).empty(), "PLE at Qwen4-MoE's widths is refused (built for Flash-Next's)");
    Meta noplee = moe();
    noplee.arr("qwen4exp.ple.layers", {});
    check(geometry_from_meta(noplee, g).empty(), "a pack with an empty PLE list is accepted");

    kernels::PleConsts c;
    check(c.eos == kernels::PLE_EOS_TOKEN_ID, "the PLE end id defaults to Flash-Next's");
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
