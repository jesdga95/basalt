// src/models/xing41/pack.cpp - reads a Xing4.1-Flash .basalt pack's meta, tensor table, and experts.layout.
#include "models/xing41/pack.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/ggml/ggml.h"

#include <cstdlib>
#include <sstream>

namespace basalt::models::xing41 {
namespace {

using core::Json;

bool req_int(const Json& obj, const std::string& key, int& out, const std::string& path, std::string& err) {
    const Json* j = obj.get(key);
    if (!j || !j->is_number()) {
        err = path + ": missing or non-numeric meta key " + key;
        return false;
    }
    out = (int) j->num();
    return true;
}

bool req_i64(const Json& obj, const std::string& key, int64_t& out, const std::string& path, std::string& err) {
    const Json* j = obj.get(key);
    if (!j || !j->is_number()) {
        err = path + ": missing or non-numeric meta key " + key;
        return false;
    }
    out = (int64_t) j->num();
    return true;
}

bool req_u64(const Json& obj, const std::string& key, uint64_t& out, const std::string& path, std::string& err) {
    const Json* j = obj.get(key);
    if (!j || !j->is_number()) {
        err = path + ": missing or non-numeric meta key " + key;
        return false;
    }
    out = j->u64();
    return true;
}

float opt_float(const Json& obj, const std::string& key, float fallback) {
    const Json* j = obj.get(key);
    return (j && j->is_number()) ? (float) j->num() : fallback;
}

int opt_int(const Json& obj, const std::string& key, int fallback) {
    const Json* j = obj.get(key);
    return (j && j->is_number()) ? (int) j->num() : fallback;
}

bool opt_bool(const Json& obj, const std::string& key, bool fallback) {
    const Json* j = obj.get(key);
    if (!j) return fallback;
    if (j->type == Json::Type::Bool) return j->b;
    if (j->is_number()) return j->num() != 0;
    return fallback;
}

bool req_ints(const Json& obj, const std::string& key, std::vector<int>& out, const std::string& path,
              std::string& err) {
    const Json* j = obj.get(key);
    if (!j || !j->is_array()) {
        err = path + ": missing or non-array meta key " + key;
        return false;
    }
    if (j->count != j->items.size()) {
        err = path + ": truncated array meta key " + key;
        return false;
    }
    out.clear();
    out.reserve(j->items.size());
    for (const Json& x : j->items) {
        if (!x.is_number()) {
            err = path + ": non-numeric element in meta key " + key;
            return false;
        }
        out.push_back((int) x.num());
    }
    return true;
}

bool req_unsigneds(const Json& obj, const std::string& key, std::vector<uint64_t>& out, const std::string& path,
                   std::string& err) {
    const Json* j = obj.get(key);
    if (!j || !j->is_array()) {
        err = path + ": missing or non-array meta key " + key;
        return false;
    }
    out.clear();
    out.reserve(j->items.size());
    for (const Json& x : j->items) {
        if (!x.is_number()) {
            err = path + ": non-numeric element in meta key " + key;
            return false;
        }
        out.push_back(x.u64());
    }
    return true;
}

bool supported_expert_type(int t) noexcept {
    switch (t) {
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_MXFP8:
            return true;
        default:
            return false;
    }
}

}  // namespace

bool parse_experts_layout(const std::string& text, const Geometry& g, uint64_t section_bytes,
                          std::vector<ExpertLayer>& out, std::string& err) {
    out.assign((size_t) g.n_layers, ExpertLayer{});
    std::istringstream iss(text);
    std::string line;
    int version = 0;
    int seen = 0;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("# experts v", 0) == 0) {
            version = std::atoi(line.c_str() + 11);
            continue;
        }
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        long long layer = -1, gu = 0, dn = 0, up = -1;
        unsigned long long off = 0, blob = 0;
        if (!(ls >> layer >> gu >> dn >> off >> blob) || (version >= 7 && !(ls >> up))) {
            err = "experts.layout: malformed line '" + line + "'";
            return false;
        }
        if (layer < g.n_dense || layer >= g.n_layers) {
            err = "experts.layout: layer " + std::to_string(layer) + " outside MoE range [" +
                  std::to_string(g.n_dense) + ", " + std::to_string(g.n_layers) + ")";
            return false;
        }
        if (version >= 7 && up != gu) {
            err = "experts.layout: layer " + std::to_string(layer) + " gate and up differ in type";
            return false;
        }
        if (!supported_expert_type((int) gu) || !supported_expert_type((int) dn)) {
            err = "experts.layout: layer " + std::to_string(layer) + " unsupported expert types " +
                  std::string(ggml_type_name((uint32_t) gu)) + "/" + ggml_type_name((uint32_t) dn);
            return false;
        }
        if (blob == 0) {
            err = "experts.layout: layer " + std::to_string(layer) + " has zero blob_bytes";
            return false;
        }
        if (out[(size_t) layer].present) {
            err = "experts.layout: duplicate layer " + std::to_string(layer);
            return false;
        }
        const uint64_t layer_bytes = (uint64_t) blob * (uint64_t) g.n_expert;
        if ((uint64_t) off > section_bytes || layer_bytes > section_bytes - (uint64_t) off) {
            err = "experts.layout: layer " + std::to_string(layer) + " exceeds experts section size";
            return false;
        }
        out[(size_t) layer] = {true, (int) gu, (int) dn, (uint64_t) off, (uint64_t) blob};
        ++seen;
    }
    const int expected = g.n_layers - g.n_dense;
    if (seen != expected) {
        err = "experts.layout: expected " + std::to_string(expected) + " MoE layers, found " + std::to_string(seen);
        return false;
    }
    return true;
}

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    p = Pack{};
    if (!p.file.open(path, err)) return false;
    if (!p.file.load_meta(err)) return false;

    const Json& meta = p.file.meta();
    const Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != "xing41") {
        err = path + ": not a xing41 pack (arch=" + (arch && arch->is_string() ? arch->s : "missing") + ")";
        return false;
    }
    const Json* kv = meta.get("gguf_kv");
    if (!kv || !kv->is_object()) {
        err = path + ": missing meta.gguf_kv";
        return false;
    }

    Geometry& g = p.geo;
    if (!req_int(*kv, "xing41.block_count", g.n_layers, path, err) ||
        !req_int(*kv, "xing41.embedding_length", g.n_embd, path, err) ||
        !req_int(*kv, "xing41.feed_forward_length", g.n_ff, path, err) ||
        !req_int(*kv, "xing41.vocab_size", g.n_vocab, path, err) ||
        !req_i64(*kv, "xing41.context_length", g.context_length, path, err) ||
        !req_int(*kv, "xing41.attention.head_count", g.n_head, path, err) ||
        !req_int(*kv, "xing41.attention.q_lora_rank", g.q_lora, path, err) ||
        !req_int(*kv, "xing41.attention.kv_lora_rank", g.kv_lora, path, err) ||
        !req_int(*kv, "xing41.attention.qk_nope_head_dim", g.qk_nope, path, err) ||
        !req_int(*kv, "xing41.attention.qk_rope_head_dim", g.qk_rope, path, err) ||
        !req_int(*kv, "xing41.attention.v_head_dim", g.v_dim, path, err) ||
        !req_int(*kv, "xing41.attention.indexer.head_count", g.idx_heads, path, err) ||
        !req_int(*kv, "xing41.attention.indexer.head_dim", g.idx_dim, path, err) ||
        !req_int(*kv, "xing41.attention.indexer.top_k", g.idx_top_k, path, err) ||
        !req_int(*kv, "xing41.expert_count", g.n_expert, path, err) ||
        !req_int(*kv, "xing41.expert_used_count", g.n_used, path, err) ||
        !req_int(*kv, "xing41.expert_feed_forward_length", g.n_ff_exp, path, err) ||
        !req_ints(*kv, "xing41.attention.indexer.types", g.indexer_types, path, err)) {
        return false;
    }

    g.n_dense = opt_int(*kv, "xing41.leading_dense_block_count", 3);
    g.n_shared = opt_int(*kv, "xing41.expert_shared_count", 1);
    g.rms_eps = opt_float(*kv, "xing41.attention.layer_norm_rms_epsilon", 1e-5f);
    g.lora_rms_eps = opt_float(*kv, "xing41.attention.lora_norm_rms_epsilon", 1e-6f);
    g.idx_ln_eps = opt_float(*kv, "xing41.attention.indexer.norm_eps", 1e-6f);
    g.rope_theta = opt_float(*kv, "xing41.rope.freq_base", 100000.0f);
    g.yarn_factor = opt_float(*kv, "xing41.rope.scaling.factor", 32.0f);
    g.yarn_orig_ctx = opt_int(*kv, "xing41.rope.scaling.original_context_length", 32768);
    g.yarn_beta_fast = opt_float(*kv, "xing41.rope.scaling.beta_fast", 32.0f);
    g.yarn_beta_slow = opt_float(*kv, "xing41.rope.scaling.beta_slow", 1.0f);
    g.yarn_mscale = opt_float(*kv, "xing41.rope.scaling.mscale", 1.0f);
    g.yarn_mscale_all_dim = opt_float(*kv, "xing41.rope.scaling.mscale_all_dim", 1.0f);
    g.routed_scale = opt_float(*kv, "xing41.expert_weights_scale", 2.5f);
    g.norm_topk_prob = opt_bool(*kv, "xing41.expert_weights_norm", true);

    if (g.n_layers <= 0 || g.n_dense < 0 || g.n_dense >= g.n_layers) {
        err = path + ": invalid layer counts (n_layers=" + std::to_string(g.n_layers) +
              ", n_dense=" + std::to_string(g.n_dense) + ")";
        return false;
    }
    if ((int) g.indexer_types.size() != g.n_layers || g.indexer_types[0] != 1) {
        err = path + ": invalid xing41.attention.indexer.types (must match block_count and start with 1)";
        return false;
    }
    g.indexer_slot.assign((size_t) g.n_layers, -1);
    int slot = 0;
    for (int l = 0; l < g.n_layers; ++l) {
        const int t = g.indexer_types[(size_t) l];
        if (t != 0 && t != 1) {
            err = path + ": indexer.types[" + std::to_string(l) + "] must be 0 or 1";
            return false;
        }
        if (t == 1) g.indexer_slot[(size_t) l] = slot++;
    }
    if (g.n_embd <= 0 || (g.n_embd % 128) != 0) {
        err = path + ": embedding_length must be a positive multiple of 128";
        return false;
    }
    if (g.n_expert <= 0 || g.n_used <= 0 || g.n_used > g.n_expert || g.n_expert > 512) {
        err = path + ": invalid expert geometry";
        return false;
    }

    const core::ModelFile::Section* gguf = p.file.find("gguf");
    if (!gguf) {
        err = path + ": missing gguf section";
        return false;
    }
    const Json* tensors = meta.get("tensors");
    if (!tensors || !tensors->is_object()) {
        err = path + ": missing meta.tensors";
        return false;
    }
    for (const auto& [name, jt] : tensors->members) {
        if (!jt.is_object()) continue;
        TensorRef tr;
        tr.name = name;
        if (!req_int(jt, "type_id", tr.type, path + " tensor " + name, err) ||
            !req_unsigneds(jt, "shape", tr.shape, path + " tensor " + name, err) ||
            !req_u64(jt, "offset", tr.offset, path + " tensor " + name, err) ||
            !req_u64(jt, "bytes", tr.bytes, path + " tensor " + name, err)) {
            return false;
        }
        if (tr.type < 0 || tr.bytes == 0 || tr.offset > gguf->bytes || tr.bytes > gguf->bytes - tr.offset) {
            err = path + ": tensor '" + tr.name + "' exceeds gguf section";
            return false;
        }
        tr.offset += gguf->offset;
        p.tensors.emplace(tr.name, std::move(tr));
    }

    const core::ModelFile::Section* exp = p.file.find("experts");
    if (!exp) {
        err = path + ": missing experts section";
        return false;
    }
    p.experts_range = p.file.range("experts");
    std::vector<uint8_t> layout_bytes;
    if (!p.file.read("experts.layout", layout_bytes, err)) return false;
    const std::string layout_text(layout_bytes.begin(), layout_bytes.end());
    if (!parse_experts_layout(layout_text, g, exp->bytes, p.experts, err)) return false;

    // Optional Layer-45 MTP speculative drafter section (`mtp` + `meta["mtp"]`).
    if (const core::ModelFile::Section* ms = p.file.find("mtp")) {
        const Json* jm = meta.get("mtp");
        if (!jm || !jm->is_object()) {
            err = path + ": has mtp section but missing meta.mtp";
            return false;
        }
        p.mtp.layer = opt_int(*jm, "layer", g.n_layers);
        const Json* mt = jm->get("tensors");
        if (!mt || !mt->is_object()) {
            err = path + ": meta.mtp missing tensors object";
            return false;
        }
        for (const auto& [name, jt] : mt->members) {
            if (!jt.is_object()) continue;
            TensorRef tr;
            tr.name = name;
            if (!req_int(jt, "type_id", tr.type, path + " mtp tensor " + name, err) ||
                !req_unsigneds(jt, "shape", tr.shape, path + " mtp tensor " + name, err) ||
                !req_u64(jt, "offset", tr.offset, path + " mtp tensor " + name, err) ||
                !req_u64(jt, "bytes", tr.bytes, path + " mtp tensor " + name, err)) {
                return false;
            }
            if (tr.type < 0 || tr.bytes == 0 || tr.offset > ms->bytes || tr.bytes > ms->bytes - tr.offset) {
                err = path + ": mtp tensor '" + tr.name + "' exceeds mtp section";
                return false;
            }
            tr.offset += ms->offset;
            p.mtp.tensors.emplace(tr.name, std::move(tr));
        }
        const Json* me = jm->get("experts");
        if (!me || !me->is_object()) {
            err = path + ": meta.mtp missing experts object";
            return false;
        }
        int gu_t = 0, d_t = 0, n_exp = 0;
        uint64_t exp_off = 0, blob_b = 0;
        if (!req_int(*me, "gu_type", gu_t, path + " meta.mtp.experts", err) ||
            !req_int(*me, "d_type", d_t, path + " meta.mtp.experts", err) ||
            !req_int(*me, "n_expert", n_exp, path + " meta.mtp.experts", err) ||
            !req_u64(*me, "offset", exp_off, path + " meta.mtp.experts", err) ||
            !req_u64(*me, "blob_bytes", blob_b, path + " meta.mtp.experts", err)) {
            return false;
        }
        const uint64_t total_exp_bytes = (uint64_t) n_exp * blob_b;
        if (n_exp != g.n_expert || blob_b == 0 || exp_off > ms->bytes || total_exp_bytes > ms->bytes - exp_off) {
            err = path + ": meta.mtp.experts out of bounds or mismatched n_expert";
            return false;
        }
        p.mtp.experts = {true, gu_t, d_t, 0, blob_b};
        p.mtp.experts_range = core::FileRange(path, ms->offset + exp_off, total_exp_bytes);
        p.mtp.present = true;
    }

    return true;
}

}  // namespace basalt::models::xing41
