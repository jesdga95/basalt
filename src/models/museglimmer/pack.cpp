// src/models/museglimmer/pack.cpp - reads the Muse Glimmer pack's meta section.
#include "models/museglimmer/pack.hpp"

#include "models/museglimmer/model.hpp"

#include "basalt/model/pack_json.hpp"

namespace basalt::models::museglimmer {
namespace {

using core::Json;
using namespace basalt::model::pack_json;

}  // namespace

bool text_table(Pack& p, std::string& err) {
    const Geometry& g = p.geo;
    const TensorRef* embd = p.find("token_embd.weight");
    p.mx8 = embd && embd->type == kTypeMxfp8;
    if (!p.mx8) return true;
    const int64_t E = g.n_embd, F = g.n_ff, qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd;
    const auto want = [&](const std::string& name, int64_t rows, int64_t K) {
        const TensorRef* t = p.find(name + ".weight");
        if (t && t->type == kTypeMxfp8 && K % 128 == 0 && rows % 16 == 0 && t->shape.size() == 2 && (int64_t) t->shape[0] == K &&
            (int64_t) t->shape[1] == rows && t->bytes == mx8_bytes(rows, K))
            return true;
        err = "an 8-bit pack's " + name + ".weight" +
              (t ? " is not MXFP8 [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    };
    if (!want("token_embd", g.vocab_rows(), E) || !want("output", g.vocab_rows(), E)) return false;
    for (int l = 0; l < g.n_layers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        if (!want(b + "attn_qgkv", 2 * qd + 2 * kd, E) || !want(b + "attn_output", E, qd) || !want(b + "ffn_gate_up", 2 * F, E) ||
            !want(b + "ffn_down", E, F))
            return false;
    }
    for (const auto& [name, t] : p.tensors) {   // the tower's (v.) and the drafter's (dflash.) tensors are an NVFP4 pack's
        if (name.starts_with("v.") || name.starts_with("dflash.")) continue;
        int n = 0;
        if (name.ends_with(".scale") || name.ends_with(".input_scale") || name.find(".ffn_gate.") != std::string::npos ||
            name.find(".ffn_up.") != std::string::npos || stq_pair_type(t.type, n) || exl3_dense_type(t.type, n)) {
            err = "an 8-bit pack holds no " + name;
            return false;
        }
    }
    return true;
}

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    if (!p.file.open(path, err) || !p.file.load_meta(err)) return false;
    const Json& meta = p.file.meta();
    const Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != "museglimmer") {
        err = path + ": not a museglimmer pack";
        return false;
    }
    const Json* kv = meta.get("gguf_kv");
    const Json* tj = meta.get("tensors");
    if (!kv || !kv->is_object() || !tj || !tj->is_object()) {
        err = path + ": meta has no gguf_kv / tensors";
        return false;
    }
    std::string missing;
    auto k = [&](const std::string& s) {
        const Json* j = kv->get("museglimmer." + s);
        if (!j && missing.empty()) missing = "museglimmer." + s;
        return j;
    };
    auto num = [&](const std::string& s) {
        const Json* j = k(s);
        return j && j->is_number() ? j->num() : 0.0;
    };
    Geometry& g = p.geo;
    g.n_layers = (int) num("block_count");
    g.n_embd = (int) num("embedding_length");
    g.n_ff = (int) num("feed_forward_length");
    g.n_head = (int) num("attention.head_count");
    g.n_kv = (int) num("attention.head_count_kv");
    g.hd = (int) num("attention.key_length");
    g.window = (int) num("attention.sliding_window");
    g.swa = bools(k("attention.sliding_window_pattern"));
    g.rms_eps = (float) num("attention.layer_norm_rms_epsilon");
    g.post_eps = (float) num("attention.post_norm_epsilon");
    g.q_scale = (float) num("attention.q_scale");
    g.rope_base = (float) num("rope.freq_base");
    g.out_mult = (float) num("output_multiplier");
    g.softcap = (float) num("final_logit_softcapping");
    g.image_token = (int) num("image_token_id");
    g.context_length = (int64_t) num("context_length");
    if (const Json* t = kv->get("tokenizer.ggml.tokens")) g.n_vocab = (int) t->count;
    if (!missing.empty()) {
        err = path + ": meta.gguf_kv lacks " + missing;
        return false;
    }
    if (g.n_layers <= 0 || (int) g.swa.size() != g.n_layers || g.n_vocab <= 0 || g.n_embd % 256 || g.n_ff % 256 || g.window <= 0 ||
        g.softcap <= 0.f || g.rms_eps <= 0.f || g.post_eps <= 0.f || g.q_scale <= 0.f || g.out_mult <= 0.f) {
        err = path + ": meta.gguf_kv's museglimmer geometry is incomplete";
        return false;
    }
    if (g.hd != kHeadDim || g.n_kv < 1 || g.n_head % g.n_kv || g.n_head > kMaxHeads || g.n_head / g.n_kv > kMaxGroup ||
        (g.n_head / g.n_kv & (g.n_head / g.n_kv - 1)) || (g.n_head * g.hd) % 256) {
        err = path + ": a Muse Glimmer attention layout this engine does not run (heads of 128, at most " +
              std::to_string(kMaxHeads) + " query heads, a power of two up to " + std::to_string(kMaxGroup) + " per key head)";
        return false;
    }
    if (kv->get("museglimmer.dflash.block_count")) {   // the drafter (tools/convert/checkpoint_museglimmer_drafter.py)
        DraftGeometry& d = g.draft;
        d.layers = (int) num("dflash.block_count");
        d.block = (int) num("dflash.block_size");
        d.mask_id = (int) num("dflash.mask_token_id");
        d.targets = ints(k("dflash.target_layers"));
        d.conv_kernel = (int) num("dflash.conv_kernel");
        d.conv_group = (int) num("dflash.conv_group");
        d.rank = (int) num("dflash.selector_rank");
        d.top_k = (int) num("dflash.selector_top_k");
        d.window = (int) num("dflash.sliding_window");
        d.n_head = (int) num("dflash.attention.head_count");
        d.n_kv = (int) num("dflash.attention.head_count_kv");
        d.hd = (int) num("dflash.attention.key_length");
        d.n_ff = (int) num("dflash.feed_forward_length");
        d.rope_base = (float) num("dflash.rope.freq_base");
        d.eps = (float) num("dflash.attention.layer_norm_rms_epsilon");
        if (!missing.empty()) {
            err = path + ": meta.gguf_kv lacks " + missing;
            return false;
        }
        bool targets_ok = (int) d.targets.size() == kTaps;
        for (int j = 0; targets_ok && j < kTaps; ++j) targets_ok = d.targets[(size_t) j] == kTapLayers[j];
        if (d.layers < 1 || d.block < 2 || d.block > kRows || d.mask_id < 0 || d.mask_id >= g.n_vocab || !targets_ok ||
            d.conv_kernel != 2 || d.conv_group < 1 || g.n_embd % d.conv_group || d.hd != 128 || d.n_kv < 1 || d.n_head % d.n_kv ||
            d.rank % 32 || d.rank < 32 || d.top_k < 1 || d.top_k > 64 || d.window < 1 || d.rope_base <= 0.f || d.eps <= 0.f) {
            err = path + ": a Muse Glimmer drafter this engine does not run (target layers 1, 13, 25, 37, 49, heads of 128, two-tap "
                  "convolutions, blocks of at most " + std::to_string(kRows) + " rows)";
            return false;
        }
    }
    for (const auto& [name, t] : tj->members) {
        TensorRef r;
        r.name = name;
        r.type = t.get("type_id") ? (int) t.get("type_id")->num() : 0;
        if (const Json* sh = t.get("shape"))
            for (const Json& dd : sh->items) r.shape.push_back(dd.u64());
        r.bytes = t.get("bytes") ? (uint64_t) t.get("bytes")->num() : 0;
        std::string section = "gguf";
        if (const Json* s = t.get("section"); s && s->is_string()) section = s->s;
        r.section = section;
        const core::ModelFile::Section* sec = p.file.find(section);
        if (!sec) {
            err = path + ": tensor " + name + " names a missing section " + section;
            return false;
        }
        int n = 0, k2 = 0;
        const bool is_pair = stq_pair_type(r.type, n);
        const bool is_exl3 = !is_pair && exl3_dense_type(r.type, k2);
        if (is_pair || is_exl3) {
            const char* kind = is_exl3 ? "EXL3_MUL1" : "STQ_PAIR1";
            if (is_exl3) n = 8 * k2;
            if (section != "stq") {
                err = path + ": " + kind + " tensor " + name + " must live in section stq, got " + section;
                return false;
            }
            if (r.shape.size() != 2) {
                err = path + ": " + kind + " tensor " + name + " needs a 2-D shape [K, rows]";
                return false;
            }
            const int64_t K = (int64_t) r.shape[0], rows = (int64_t) r.shape[1];
            if (K <= 0 || rows <= 0 || K % 128 != 0 || rows % 128 != 0) {
                err = path + ": " + kind + " tensor " + name + " geometry " + std::to_string(rows) + "x" + std::to_string(K) +
                      " is not divisible by 128";
                return false;
            }
            const uint64_t want = stq_pair_blob_bytes(rows, K, n);
            if (r.bytes != want) {
                err = path + ": " + kind + " tensor " + name + " has " + std::to_string(r.bytes) + " bytes, expected " +
                      std::to_string(want);
                return false;
            }
            if (is_pair) {
                if (const Json* rn = t.get("rate_n"); rn && rn->is_number() && (int) rn->num() != n) {
                    err = path + ": STQ_PAIR1 tensor " + name + " rate_n " + std::to_string((int) rn->num()) +
                          " does not match type_id rate " + std::to_string(n);
                    return false;
                }
            }
            if (const Json* off = t.get("offset"); !off || off->u64() % 256 != 0) {
                err = path + ": " + kind + " tensor " + name + " offset is not 256-byte aligned";
                return false;
            } else if (off->u64() > sec->bytes || r.bytes > sec->bytes - off->u64()) {
                err = path + ": " + kind + " tensor " + name + " extends past section stq";
                return false;
            }
            r.rate_n = n;
            r.exl3_k2 = k2;
            p.has_stq = true;
            if (is_exl3) p.has_exl3 = true;
        }
        r.offset = sec->offset + t.get("offset")->u64();
        p.tensors.emplace(name, std::move(r));
    }
    if (!text_table(p, err)) {
        err = path + ": " + err;
        return false;
    }
    if (p.has_stq) {
        const Json* sm = meta.get("stq");
        if (!sm || !sm->is_object()) {
            err = path + ": STQ/EXL3 pack has no meta.stq";
            return false;
        }
        auto eq = [&](const char* k, const char* want) {
            const Json* j = sm->get(k);
            return j && j->is_string() && j->s == want;
        };
        const bool ok_pair = !p.has_exl3 && eq("format", "stq dense pair1 v1") && eq("codebook", "pair1-w16-v1") &&
                             eq("codebook_digest", "c089b4eb") && eq("tile_order", "pair_major");
        const bool ok_exl3 = p.has_exl3 && eq("format", "exl3 dense mul1 v1") && eq("codebook", "mul1") &&
                             eq("tile_order", "pair_major");
        if (!ok_pair && !ok_exl3) {
            err = path + ": meta.stq does not name a supported dense trellis format (pair1-w16-v1 or exl3 mul1)";
            return false;
        }
        if (const Json* h = sm->get("hadamard"); !h || !h->is_number() || (int) h->num() != 128) {
            err = path + ": meta.stq.hadamard must be 128";
            return false;
        }
        if (!p.file.find("stq.layout")) {
            err = path + ": STQ/EXL3 pack has no stq.layout section";
            return false;
        }
        std::vector<uint8_t> layout;
        if (!p.file.read("stq.layout", layout, err)) return false;
        const std::string text((const char*) layout.data(), layout.size());
        if (ok_pair) {
            if (text.rfind("# stq dense pair1 v1", 0) != 0 || text.find("codebook=pair1-w16-v1") == std::string::npos ||
                text.find("tile_order=pair_major") == std::string::npos || text.find("digest=c089b4eb") == std::string::npos) {
                err = path + ": stq.layout does not carry the dense pair1-w16-v1 header";
                return false;
            }
        } else {
            if (text.rfind("# exl3 dense mul1 v1", 0) != 0 || text.find("codebook=mul1") == std::string::npos ||
                text.find("tile_order=pair_major") == std::string::npos) {
                err = path + ": stq.layout does not carry the dense exl3 mul1 header";
                return false;
            }
        }
    }
    return true;
}

}  // namespace basalt::models::museglimmer
