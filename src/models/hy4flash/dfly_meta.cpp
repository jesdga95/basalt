// src/models/hy4flash/dfly_meta.cpp - the host side of the DFly2 drafter that needs no device: the pack's record, the
// tensors it must hold, the draft loop, and the flags.
#include "models/hy4flash/dfly_internal.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/model/pack_json.hpp"
#include "basalt/models/hy4flash/dfly_kernels.hpp"
#include "basalt/program/options.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace basalt::models::hy4flash {

core::Conv DflySpec::conversion(bool gguf_q8) const {
    if (gguf_q8) return core::Conv::Copy;
    if (f32) return core::Conv::Bf16ToF32;
    if (q4) return core::Conv::Bf16ToQ4_0;
    if (q8) return core::Conv::Bf16ToQ8_0;
    return core::Conv::Copy;
}

uint64_t DflySpec::elems() const {
    uint64_t n = 1;
    for (uint64_t d : shape) n *= d;
    return n;
}

namespace {

using core::Json;
using namespace basalt::model::pack_json;

}  // namespace

bool parse_dfly_meta(const Json& d, uint64_t section_offset, uint64_t section_bytes, DflyPack& out, std::string& err) {
    out = DflyPack{};
    if (!d.is_object()) return true;
    auto num = [&](const char* k, double dflt) {
        const Json* j = d.get(k);
        return j && j->is_number() ? j->num() : dflt;
    };
    DflyDims& m = out.dims;
    m.layers = (int) num("layers", 0);
    if (d.get("logit_correction_rank")) {
        if (num("logit_correction_rank", 0) != 128 || num("vocab_size", 0) != 120832 || m.layers != 5) {
            err = "meta.dfly2: unsupported Hy4.1 logit correction dimensions";
            return false;
        }
        m.lc_rank = 128;
        m.vocab = 120832;
    }
    const Json* fmt = d.get("format");
    m.gguf_q8 = fmt && fmt->s == "gguf-q8_0";
    if (fmt && !m.gguf_q8 && fmt->s != "safetensors") {
        err = "meta.dfly2: unknown drafter format";
        return false;
    }
    if (m.gguf_q8 && !m.lc_rank) {
        err = "GGUF Q8_0 drafting requires DFly2.1";
        return false;
    }
    m.mask_id = (int) num("mask_token_id", -1);
    m.topk = (int) num("target_index_topk", 2048);
    m.kv_layers = ints(d.get("target_kv_layers"));
    m.idx_layers = ints(d.get("target_index_layers"));
    if (num("context_local_window", 0) != 0) {
        err = "meta.dfly2: a local window of the context is not run";
        return false;
    }
    if (m.layers < 1 || m.layers > kDflyMaxLayers || (int) m.kv_layers.size() != m.layers || (int) m.idx_layers.size() != m.layers ||
        m.mask_id < 0) {
        err = "meta.dfly2: layers, target_kv_layers, target_index_layers or mask_token_id are missing or disagree";
        return false;
    }
    const Json* tj = d.get("tensors");
    if (!tj || !tj->is_object()) {
        err = "meta.dfly2 has no tensors";
        return false;
    }
    for (const auto& [name, t] : tj->members) {
        const Json* dt = t.get("dtype");
        if (!dt || (m.gguf_q8 ? (dt->s != "Q8_0" && dt->s != "F32") : dt->s != "BF16")) {
            err = "meta.dfly2: " + name + (m.gguf_q8 ? " is not Q8_0 or F32" : " is not BF16");
            return false;
        }
        DflyTensor r;
        const Json *off = t.get("offset"), *by = t.get("bytes"), *sh = t.get("shape");
        if (!off || off->type != Json::Type::Int || off->neg || !by || by->type != Json::Type::Int || by->neg ||
            !sh || !sh->is_array()) {
            err = "meta.dfly2: " + name + " has no valid offset, bytes or shape";
            return false;
        }
        if (off->u64() > section_bytes || by->u64() > section_bytes - off->u64() || (m.gguf_q8 && off->u64() % 32)) {
            err = "meta.dfly2: " + name + " has an invalid section range or alignment";
            return false;
        }
        r.q8 = dt->s == "Q8_0";
        r.offset = section_offset + off->u64();
        r.bytes = by->u64();
        for (const Json& x : sh->items) {
            if (x.type != Json::Type::Int || x.neg) {
                err = "meta.dfly2: " + name + " has an invalid dimension";
                return false;
            }
            r.shape.push_back(x.u64());
        }
        out.tensors.emplace(name, std::move(r));
    }
    out.present = true;
    return true;
}

std::vector<DflySpec> dfly_specs(const DflyDims& d) {
    const uint64_t E = (uint64_t) d.E, H = (uint64_t) d.heads, F = (uint64_t) d.ffn, Q = (uint64_t) d.q_lora, C = (uint64_t) d.hc_ffn;
    std::vector<DflySpec> v;
    auto add = [&](std::string n, std::vector<uint64_t> s, bool f32 = false) { v.push_back({std::move(n), std::move(s), f32, false}); };
    auto q8 = [&](std::string n, std::vector<uint64_t> s) { v.push_back({std::move(n), std::move(s), false, true}); };
    auto compact = [&](std::string n, std::vector<uint64_t> s) {
        v.push_back({std::move(n), std::move(s), false, d.gguf_q8, !d.gguf_q8});
    };
    for (int i = 0; i < d.layers; ++i) {
        const std::string p = std::to_string(i) + ".";
        add(p + "input_layernorm.weight", {E}, true);
        add(p + "post_attention_layernorm.weight", {E}, true);
        compact(p + "mlp.gate_proj.weight", {F, E});
        compact(p + "mlp.up_proj.weight", {F, E});
        compact(p + "mlp.down_proj.weight", {E, F});
        q8(p + "self_attn.q_a_proj.weight", {Q, E});
        add(p + "self_attn.q_a_layernorm.weight", {Q}, true);
        q8(p + "self_attn.q_b_proj.weight", {H * 256, Q});
        q8(p + "self_attn.kv_a_proj_with_mqa.weight", {576, E});
        add(p + "self_attn.kv_a_layernorm.weight", {512}, true);
        if (d.gguf_q8) {
            q8(p + "self_attn.k_b_proj.weight", {H, kDflyRank, kDflyNope});
            q8(p + "self_attn.v_b_proj.weight", {H, kDflyV, kDflyRank});
        } else {
            add(p + "self_attn.kv_b_proj.weight", {H * kDflyKvbHead, kDflyRank});
        }
        compact(p + "self_attn.linear_gate.weight", {H * 256, E});
        compact(p + "self_attn.o_proj.weight", {E, H * 256});
        add(p + "self_attn.post_proj_norm.weight", {E}, true);
        add(p + "self_attn.learnable_sink_param", {H}, true);
    }
    add("final_norm.weight", {E}, true);
    q8("mtp_fusion.eh_proj.weight", {E, 2 * E});
    add("mtp_fusion.enorm.weight", {E}, true);
    add("mtp_fusion.hnorm.weight", {E}, true);
    add("mtp_fusion.gate", {E}, true);
    const std::string c = d.correction_prefix();
    const uint64_t rank = (uint64_t) d.lc_rank;
    q8(c + "gate_proj.weight", {C, 2 * E});
    q8(c + "up_proj.weight", {C, 2 * E});
    q8(c + "down_proj.weight", {rank ? rank : E, C});
    add(c + "hidden_norm.weight", {E}, true);
    add(c + "embed_norm.weight", {E}, true);
    if (rank) {
        add("mtp_fusion.gate1", {E}, true);
        add("mtp_fusion.gate2", {E}, true);
        add(c + "slot_scale", {kDflyMaxDrafts}, true);
        q8(c + "out_proj.weight", {(uint64_t) d.vocab, rank});
    }
    add("confidence_head.proj.weight", {1, E + rank}, true);
    add("confidence_head.proj.bias", {1}, true);
    return v;
}

bool dfly_check_shapes(const std::map<std::string, DflyTensor>& tensors, DflyDims& d, std::string& err) {
    auto shape = [&](const char* n) -> const std::vector<uint64_t>* {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second.shape;
    };
    const auto *fn = shape("final_norm.weight"), *gp = shape("0.mlp.gate_proj.weight"), *qa = shape("0.self_attn.q_a_proj.weight"),
               *lg = shape("0.self_attn.linear_gate.weight"), *hg = shape((d.correction_prefix() + "gate_proj.weight").c_str());
    if (!fn || fn->size() != 1 || !gp || gp->size() != 2 || !qa || qa->size() != 2 || !lg || lg->size() != 2 || !hg || hg->size() != 2) {
        err = "dfly: missing or malformed norm, MLP, attention or correction projection";
        return false;
    }
    if ((*fn)[0] == 0 || (*gp)[0] == 0 || (*qa)[0] == 0 || (*lg)[0] == 0 || (*lg)[0] % 256 != 0 || (*hg)[0] == 0) {
        err = "dfly: one or more drafter dimensions are zero or not aligned";
        return false;
    }
    d.E = (int) (*fn)[0];
    d.ffn = (int) (*gp)[0];
    d.q_lora = (int) (*qa)[0];
    d.heads = (int) ((*lg)[0] / 256);
    d.hc_ffn = (int) (*hg)[0];
    if (d.lc_rank && (d.E != 3072 || d.hc_ffn != 3072 || d.q_lora != 1024 || d.heads != 32 || d.ffn != 9216)) {
        err = "dfly: unexpected Hy4.1 drafter geometry";
        return false;
    }
    const auto specs = dfly_specs(d);
    if (d.gguf_q8 && tensors.size() != specs.size()) {
        err = "dfly: unexpected GGUF tensor count";
        return false;
    }
    for (const DflySpec& s : specs) {
        auto it = tensors.find(s.name);
        if (it == tensors.end()) {
            err = "dfly: no tensor " + s.name;
            return false;
        }
        const DflyTensor& t = it->second;
        if ((d.gguf_q8 && t.q8 != s.q8) || t.shape != s.shape || !s.whole_rows() ||
            t.bytes != (d.gguf_q8 ? s.bytes() : s.elems() * 2)) {
            err = "dfly: wrong type, shape or byte count for " + s.name;
            return false;
        }
    }
    return true;
}

float dfly_sampled_chance(float confidence, float top_prob) {
    // The heads are correlated. Temper their combined odds and discount for the target's sampling.
    // Keep finite odds even if the sigmoid or softmax rounded to an endpoint.
    const float q = std::clamp(top_prob, 1e-6f, 1.0f - 1e-6f);
    const float c = std::clamp(confidence, 1e-6f, 1.0f - 1e-6f);
    const float yes = std::cbrt(c * q);
    const float no = std::cbrt((1.0f - c) * (1.0f - q));
    return yes / (yes + 4.f * no);
}

bool dfly_draft_loop(int n, int32_t anchor, const std::function<bool(int, int32_t, int32_t&, float&, bool&)>& step, int32_t* ids,
                     float* conf, int& made) {
    int32_t prev = anchor;
    for (made = 0; made < n; ++made) {
        bool go = true;
        if (!step(made, prev, ids[made], conf[made], go)) return false;
        if (!go) break;
        prev = ids[made];
    }
    return true;
}

void dfly_finish_flags(program::CommonOptions& o) {
    core::ModelFile file;
    std::string err;
    const bool opened = !o.model.empty() && file.open(o.model, err);
    const bool drafter = opened && file.find("dfly") != nullptr;
    // the pack's drafter offers a whole block (the window policy takes the rows that pay) unless --spec caps it;
    // prompt lookup (suffix_draft) can fill up to kDflyMaxWindow rows even when the pack carries no drafter
    if (!o.spec_given) {
        o.spec = o.suffix_draft > 0 ? kDflyMaxWindow : 0;
        if (drafter && o.suffix_draft <= 0) {
            const Json* meta = file.load_meta(err) ? file.meta().get("dfly2") : nullptr;
            o.spec = meta && meta->get("logit_correction_rank") ? kDflyMaxDrafts + 1 : kDflyBlock;
        }
        if (opened && !drafter)
            basalt::log::info("basalt hy4flash", "no dfly section: %s", o.spec >= 2 ? "prompt lookup" : "plain decode");
    }
    if (o.spec >= 2 && o.spec_oracle.empty() && !drafter && o.suffix_draft <= 0) {
        basalt::log::warn("basalt hy4flash", "--spec %d off: the pack has no dfly section", o.spec);
        o.spec = 0;
    }
}

}  // namespace basalt::models::hy4flash
