// src/models/hy4flash/dfly_meta.cpp - the host side of the DFly2 drafter that needs no device: the pack's record, the
// tensors it must hold, the draft loop, and the flags.
#include "models/hy4flash/dfly_internal.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/kernels/q80_screen.hpp"
#include "basalt/log.hpp"
#include "basalt/model/pack_json.hpp"
#include "basalt/models/hy4flash/dfly_kernels.hpp"
#include "basalt/program/options.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace basalt::models::hy4flash {

bool DflySpec::whole_rows() const {
    if (type != GGML_TYPE_Q8_0 && type != kTypeQ4_0) return true;
    return shape.size() >= 2 && shape.back() % 32 == 0;
}

core::Conv DflySpec::conversion(int source_type) const {
    if (source_type != kTypeBF16) return core::Conv::Copy;
    switch (type) {
        case kTypeF32: return core::Conv::Bf16ToF32;
        case kTypeQ4_0: return core::Conv::Bf16ToQ4_0;
        case GGML_TYPE_Q8_0: return core::Conv::Bf16ToQ8_0;
        default: return core::Conv::Copy;
    }
}

uint64_t DflySpec::bytes() const {
    // The device layout is the same whether stored directly or produced by the BF16 loader.
    return core::conv_out_bytes(conversion(kTypeBF16), elems() * sizeof(uint16_t));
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
    if (d.type == Json::Type::Null) return true;
    if (!d.is_object()) {
        err = "meta.dfly2 must be an object or null";
        return false;
    }
    auto num = [&](const char* k, double dflt) { return num_or(d.get(k), dflt); };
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
        DflyTensor r;
        const Json* dt = t.get("dtype");
        if (m.gguf_q8) {
            if (dt && dt->s == "Q8_0") r.type = GGML_TYPE_Q8_0;
            else if (dt && dt->s == "F32") r.type = kTypeF32;
            else {
                err = "meta.dfly2: " + name + " is not Q8_0 or F32";
                return false;
            }
        } else if (!dt || dt->s != "BF16") {
            err = "meta.dfly2: " + name + " is not BF16";
            return false;
        }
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
    const int proj = d.gate_mlp_type();
    auto add = [&](std::string name, std::vector<uint64_t> shape, int type) {
        v.push_back({std::move(name), std::move(shape), type});
    };
    for (int i = 0; i < d.layers; ++i) {
        const std::string p = std::to_string(i) + ".";
        add(p + "input_layernorm.weight", {E}, kTypeF32);
        add(p + "post_attention_layernorm.weight", {E}, kTypeF32);
        add(p + "mlp.gate_proj.weight", {F, E}, proj);
        add(p + "mlp.up_proj.weight", {F, E}, proj);
        add(p + "mlp.down_proj.weight", {E, F}, proj);
        add(p + "self_attn.q_a_proj.weight", {Q, E}, GGML_TYPE_Q8_0);
        add(p + "self_attn.q_a_layernorm.weight", {Q}, kTypeF32);
        add(p + "self_attn.q_b_proj.weight", {H * 256, Q}, GGML_TYPE_Q8_0);
        add(p + "self_attn.kv_a_proj_with_mqa.weight", {576, E}, GGML_TYPE_Q8_0);
        add(p + "self_attn.kv_a_layernorm.weight", {512}, kTypeF32);
        if (d.gguf_q8) {
            add(p + "self_attn.k_b_proj.weight", {H, kDflyRank, kDflyNope}, GGML_TYPE_Q8_0);
            add(p + "self_attn.v_b_proj.weight", {H, kDflyV, kDflyRank}, GGML_TYPE_Q8_0);
        } else {
            add(p + "self_attn.kv_b_proj.weight", {H * kDflyKvbHead, kDflyRank}, kTypeBF16);
        }
        add(p + "self_attn.linear_gate.weight", {H * 256, E}, proj);
        add(p + "self_attn.o_proj.weight", {E, H * 256}, proj);
        add(p + "self_attn.post_proj_norm.weight", {E}, kTypeF32);
        add(p + "self_attn.learnable_sink_param", {H}, kTypeF32);
    }
    add("final_norm.weight", {E}, kTypeF32);
    add("mtp_fusion.eh_proj.weight", {E, 2 * E}, GGML_TYPE_Q8_0);
    add("mtp_fusion.enorm.weight", {E}, kTypeF32);
    add("mtp_fusion.hnorm.weight", {E}, kTypeF32);
    add("mtp_fusion.gate", {E}, kTypeF32);
    const std::string c = d.correction_prefix();
    const uint64_t rank = (uint64_t) d.lc_rank;
    add(c + "gate_proj.weight", {C, 2 * E}, GGML_TYPE_Q8_0);
    add(c + "up_proj.weight", {C, 2 * E}, GGML_TYPE_Q8_0);
    add(c + "down_proj.weight", {rank ? rank : E, C}, GGML_TYPE_Q8_0);
    add(c + "hidden_norm.weight", {E}, kTypeF32);
    add(c + "embed_norm.weight", {E}, kTypeF32);
    if (rank) {
        add("mtp_fusion.gate1", {E}, kTypeF32);
        add("mtp_fusion.gate2", {E}, kTypeF32);
        add(c + "slot_scale", {kDflyMaxDrafts}, kTypeF32);
        add(c + "out_proj.weight", {(uint64_t) d.vocab, rank}, GGML_TYPE_Q8_0);
    }
    add("confidence_head.proj.weight", {1, E + rank}, kTypeF32);
    add("confidence_head.proj.bias", {1}, kTypeF32);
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
        const int file_type = d.gguf_q8 ? s.type : kTypeBF16;
        const uint64_t file_bytes = d.gguf_q8 ? s.bytes() : s.elems() * sizeof(uint16_t);
        if (t.type != file_type || t.shape != s.shape || !s.whole_rows() || t.bytes != file_bytes) {
            err = "dfly: wrong type, shape or byte count for " + s.name;
            return false;
        }
    }
    return true;
}

bool dfly_check_target(const Pack& pack, DflyDims& d, std::string& err) {
    const Geometry& g = pack.geo;
    if (d.lc_rank && d.vocab != g.n_vocab) {
        err = "logit correction vocabulary differs from the target";
        return false;
    }
    if (!d.lc_rank && pack.tensors.at("output.weight").type != kTypeBF16) {
        err = "a quantized output head requires DFly2.1 for drafting";
        return false;
    }
    if (!d.lc_rank && !kernels::q80_screen_supported(d.E)) {
        err = "no draft head screen for a width of " + std::to_string(d.E);
        return false;
    }
    if (d.E != g.n_embd || d.mask_id >= g.n_vocab || d.topk != g.idx_top_k) {
        err = "the drafter's width, mask token or selection width are not the target's";
        return false;
    }
    for (int i = 0; i < d.layers; ++i) {
        const int kv = d.kv_layers[(size_t) i], ix = d.idx_layers[(size_t) i];
        if (kv < 0 || kv >= g.n_layers || ix < 0 || ix >= g.n_layers || g.swa[(size_t) kv] || !g.indexed[(size_t) ix]) {
            err = "draft layer " + std::to_string(i) + " names a target layer that is not a sparse one";
            return false;
        }
        if (g.heads[(size_t) kv] != d.heads) {
            err = "draft layer " + std::to_string(i) + "'s head count does not match target layer " + std::to_string(kv);
            return false;
        }
    }
    d.vocab = g.n_vocab;
    d.rms_eps = g.rms_eps;
    d.rope_base = g.rope_base;
    return true;
}

bool read_dfly_pack(const Pack& pack, DflyPack& out, std::string& err) {
    const Json* meta = pack.file.meta().get("dfly2");
    if (!meta || meta->type == Json::Type::Null) {
        out = DflyPack{};
        return true;
    }
    const auto* sec = pack.file.find("dfly");
    if (!sec) {
        err = "meta.dfly2 names no dfly section";
        return false;
    }
    return parse_dfly_meta(*meta, sec->offset, sec->bytes, out, err) && dfly_check_shapes(out.tensors, out.dims, err) &&
           dfly_check_target(pack, out.dims, err);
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
