// src/models/museglimmer/pack.cpp - reads the Muse Glimmer pack's meta section.
#include "models/museglimmer/pack.hpp"

#include "models/museglimmer/model.hpp"

#include "basalt/model/pack_json.hpp"

namespace basalt::models::museglimmer {
namespace {

using core::Json;
using namespace basalt::model::pack_json;

/// The key=value tokens of an stq.layout header: line 0 "# stq dense pair1 v1" (its suffix may carry tokens) and the
/// '#' comment lines that follow it; the first non-# non-empty line ends the header, so a data row cannot spoof one.
/// False with `err` when line 0 is not the header or `codebook=` appears twice.
bool stq_layout_header(const std::string& text, std::string& codebook, bool& codebook_seen, std::string& tile_order,
                       std::string& digest, std::string& hadamard, std::string& err) {
    std::vector<std::string> lines;
    size_t b = 0;
    for (;;) {
        const size_t nl = text.find('\n', b);
        std::string ln = nl == std::string::npos ? text.substr(b) : text.substr(b, nl - b);
        if (!ln.empty() && ln.back() == '\r') ln.pop_back();
        lines.push_back(std::move(ln));
        if (nl == std::string::npos) break;
        b = nl + 1;
    }
    const std::string kHeader = "# stq dense pair1 v1";
    if (lines[0] != kHeader && !lines[0].starts_with(kHeader + " ")) {
        err = "stq.layout line 0 is not \"" + kHeader + "\"";
        return false;
    }
    std::string tokens;
    if (lines[0].size() > kHeader.size()) tokens = lines[0].substr(kHeader.size() + 1);
    bool dup = false;
    const auto scan = [&](const std::string& s) {
        size_t i = 0;
        while (i < s.size()) {
            while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i;
            const size_t j = i;
            while (i < s.size() && s[i] != ' ' && s[i] != '\t') ++i;
            if (i == j) continue;
            const std::string tok = s.substr(j, i - j);
            const size_t eq = tok.find('=');
            if (eq == std::string::npos) continue;
            const std::string key = tok.substr(0, eq), val = tok.substr(eq + 1);
            if (key == "codebook") {
                if (codebook_seen)
                    dup = true;
                else {
                    codebook_seen = true;
                    codebook = val;
                }
            } else if (key == "tile_order")
                tile_order = val;
            else if (key == "digest")
                digest = val;
            else if (key == "hadamard")
                hadamard = val;
        }
    };
    scan(tokens);
    for (size_t li = 1; li < lines.size(); ++li) {
        if (lines[li].empty()) continue;
        if (lines[li].front() != '#') break;
        scan(lines[li].substr(1));
    }
    if (dup) {
        err = "stq.layout header carries codebook= twice";
        return false;
    }
    return true;
}

/// The key=value tokens of an exl3.layout header: line 0 "# exl3 dense mul1 v1" (its suffix may carry tokens) and the
/// '#' comment lines that follow it; the first non-# non-empty line ends the header, so a data row cannot spoof one.
/// False with `err` when line 0 is not the header or a required token is missing or carries another value.
bool exl3_layout_header(const std::string& text, std::string& err) {
    std::vector<std::string> lines;
    size_t b = 0;
    for (;;) {
        const size_t nl = text.find('\n', b);
        std::string ln = nl == std::string::npos ? text.substr(b) : text.substr(b, nl - b);
        if (!ln.empty() && ln.back() == '\r') ln.pop_back();
        lines.push_back(std::move(ln));
        if (nl == std::string::npos) break;
        b = nl + 1;
    }
    const std::string kHeader = "# exl3 dense mul1 v1";
    if (lines[0] != kHeader && !lines[0].starts_with(kHeader + " ")) {
        err = "exl3.layout line 0 is not \"" + kHeader + "\"";
        return false;
    }
    std::string codebook, tile_order, hadamard, mult;
    const auto scan = [&](const std::string& s) {
        size_t i = 0;
        while (i < s.size()) {
            while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i;
            const size_t j = i;
            while (i < s.size() && s[i] != ' ' && s[i] != '\t') ++i;
            if (i == j) continue;
            const std::string tok = s.substr(j, i - j);
            const size_t eq = tok.find('=');
            if (eq == std::string::npos) continue;
            const std::string key = tok.substr(0, eq), val = tok.substr(eq + 1);
            if (key == "codebook") codebook = val;
            else if (key == "tile_order") tile_order = val;
            else if (key == "hadamard") hadamard = val;
            else if (key == "mult") mult = val;
        }
    };
    if (lines[0].size() > kHeader.size()) scan(lines[0].substr(kHeader.size() + 1));
    for (size_t li = 1; li < lines.size(); ++li) {
        if (lines[li].empty()) continue;
        if (lines[li].front() != '#') break;
        scan(lines[li].substr(1));
    }
    if (codebook != "mul1" || tile_order != "pair_major" || hadamard != "128" || mult != "83dcd12d") {
        err = "exl3.layout header does not carry codebook=mul1 tile_order=pair_major hadamard=128 mult=83dcd12d";
        return false;
    }
    return true;
}

}  // namespace

std::string dense_exl3_tensor_error(const Geometry& g, const std::string& name, const TensorRef* t, int k2, int64_t rows,
                                    int64_t K, uint64_t dst_cap) {
    const std::string full = name + ".weight";
    const int n_parts = t->n_parts;
    const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd;
    const std::string perr = dense_exl3_parts_error(full, n_parts, rows, K, g.n_embd, qd, kd);
    if (!perr.empty()) return perr;
    if (t->section != "exl3" || t->shape.size() != 2 || (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows ||
        t->bytes != dense_exl3_blob_bytes(rows, K, k2, n_parts) || t->bytes > dst_cap)
        return full + ": malformed dense EXL3 mul1 tensor";
    return {};
}

void dense_exl3_stq_mat(const Geometry& g, const std::string& name, const TensorRef* t, int k2, int64_t rows, int64_t K,
                        const void* dev, StqMat& stq) {
    const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd;
    stq.blob = static_cast<const uint8_t*>(dev);
    stq.rows = rows, stq.K = K, stq.rate_n = 0, stq.window = 16, stq.k2 = k2, stq.n_parts = t->n_parts;
    dense_exl3_part_ends(name + ".weight", t->n_parts, rows, qd, kd, stq.part_end);
    stq.bytes = t->bytes;
}

void add_dense_head(Pack& p) {
    TensorRef t;
    t.name = "output.weight";
    t.type = basalt::kernels::cpu::kDenseExl3TypeBase + 12;   // a dense EXL3 type within the admitted set
    p.tensors.emplace(t.name, std::move(t));
}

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
            name.find(".ffn_up.") != std::string::npos || stq_pair_type(t.type, n) ||
            basalt::kernels::cpu::dense_exl3_k2(t.type) > 0) {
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
    bool has_stq_pair = false, has_exl3 = false;
    bool has_stq_w16 = false, has_stq_w18 = false;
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
        int n = 0;
        const bool pair1 = stq_pair_type(r.type, n);
        if (pair1) {
            if (section != "stq") {
                err = path + ": STQ_PAIR1 tensor " + name + " must live in section stq, got " + section;
                return false;
            }
            if (r.shape.size() != 2) {
                err = path + ": STQ_PAIR1 tensor " + name + " needs a 2-D shape [K, rows]";
                return false;
            }
            const int64_t K = (int64_t) r.shape[0], rows = (int64_t) r.shape[1];
            if (K <= 0 || rows <= 0 || K % 128 != 0 || rows % 128 != 0) {
                err = path + ": STQ_PAIR1 tensor " + name + " geometry " + std::to_string(rows) + "x" + std::to_string(K) +
                      " is not divisible by 128";
                return false;
            }
            const uint64_t want = stq_pair_blob_bytes(rows, K, n);
            if (r.bytes != want) {
                err = path + ": STQ_PAIR1 tensor " + name + " has " + std::to_string(r.bytes) + " bytes, expected " +
                      std::to_string(want) + " for rate n=" + std::to_string(n);
                return false;
            }
            if (const Json* rn = t.get("rate_n"); rn && rn->is_number() && (int) rn->num() != n) {
                err = path + ": STQ_PAIR1 tensor " + name + " rate_n " + std::to_string((int) rn->num()) +
                      " does not match type_id rate " + std::to_string(n);
                return false;
            }
            if (const Json* off = t.get("offset"); !off || off->u64() % 256 != 0) {
                err = path + ": STQ_PAIR1 tensor " + name + " offset is not 256-byte aligned";
                return false;
            } else if (off->u64() > sec->bytes || r.bytes > sec->bytes - off->u64()) {
                err = path + ": STQ_PAIR1 tensor " + name + " extends past section stq";
                return false;
            }
            r.rate_n = n;
            p.has_stq = true;   // dense trellis present
            has_stq_pair = true;
            if (name.starts_with("dflash."))
                p.has_stq_drafter = true;
            else
                p.has_stq_trunk = true;
            if (r.type >= 217)
                has_stq_w18 = true;
            else
                has_stq_w16 = true;
        }
        // W18 PAIR1 ids 224..227 sit inside the 224..240 dense block: the PAIR1 branch above owns them and they skip
        // the dense refusal and the dense handling.
        const int k2 = pair1 ? 0 : basalt::kernels::cpu::dense_exl3_k2(r.type);
        const int dk2 = !pair1 && r.type >= basalt::kernels::cpu::kDenseExl3TypeBase + 2 &&
                                r.type <= basalt::kernels::cpu::kDenseExl3TypeBase + 16
                            ? r.type - basalt::kernels::cpu::kDenseExl3TypeBase : 0;
        if (dk2 != 0 && k2 == 0) {   // in the 224..240 block but not admitted: refuse with the reason
            err = (dk2 & 1) ? path + ": dense EXL3 tensor " + name + " has odd k2 " + std::to_string(dk2) +
                                  " (CPU refs take even k2 only; only k2 8 or 12 admitted)"
                            : path + ": dense EXL3 tensor " + name + " has k2 " + std::to_string(dk2) +
                                  " not admitted (only k2 8 or 12)";
            return false;
        }
        if (k2 != 0) {
            if (section != "exl3") {
                err = path + ": dense EXL3 tensor " + name + " must live in section exl3, got " + section;
                return false;
            }
            if (r.shape.size() != 2) {
                err = path + ": dense EXL3 tensor " + name + " needs a 2-D shape [K, rows]";
                return false;
            }
            const int64_t K = (int64_t) r.shape[0], rows = (int64_t) r.shape[1];
            if (K <= 0 || rows <= 0 || K % 128 != 0 || rows % 128 != 0) {
                err = path + ": dense EXL3 tensor " + name + " geometry " + std::to_string(rows) + "x" +
                      std::to_string(K) + " is not divisible by 128";
                return false;
            }
            if (!t.get("n_parts") || !t.get("n_parts")->is_number()) {
                err = path + ": dense EXL3 tensor " + name + " has no n_parts";
                return false;
            }
            const int n_parts = (int) t.get("n_parts")->num();
            const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd;
            const std::string perr = dense_exl3_parts_error(name, n_parts, rows, K, g.n_embd, qd, kd);
            if (!perr.empty()) {
                err = path + ": " + perr;
                return false;
            }
            if (dense_exl3_is_qgkv(name)) {
                const Json* prs = t.get("part_rows");
                if (!prs || prs->items.size() != 4) {
                    err = path + ": dense EXL3 tensor " + name + " needs part_rows[4]";
                    return false;
                }
                if ((int64_t) prs->items[0].num() != qd || (int64_t) prs->items[1].num() != qd ||
                    (int64_t) prs->items[2].num() != kd || (int64_t) prs->items[3].num() != kd) {
                    err = path + ": dense EXL3 tensor " + name + " part_rows must be {qd, qd, kd, kd}";
                    return false;
                }
            } else if (t.get("part_rows")) {
                err = path + ": dense EXL3 tensor " + name + " carries part_rows but is not attn_qgkv";
                return false;
            }
            const uint64_t want = dense_exl3_blob_bytes(rows, K, k2, n_parts);
            if (r.bytes != want) {
                err = path + ": dense EXL3 tensor " + name + " has " + std::to_string(r.bytes) + " bytes, expected " +
                      std::to_string(want) + " for k2=" + std::to_string(k2) + " n_parts=" + std::to_string(n_parts);
                return false;
            }
            for (int c = 0; c + 1 < n_parts; ++c) {
                const int64_t end = (c == 0 ? qd : (c == 1 ? 2 * qd : 2 * qd + kd));
                if (end % 128 != 0) {
                    err = path + ": dense EXL3 tensor " + name + " part boundary " + std::to_string(end) +
                          " is not a multiple of 128";
                    return false;
                }
            }
            if (const Json* off = t.get("offset"); !off || off->u64() % 256 != 0) {
                err = path + ": dense EXL3 tensor " + name + " offset is not 256-byte aligned";
                return false;
            } else if (off->u64() > sec->bytes || r.bytes > sec->bytes - off->u64()) {
                err = path + ": dense EXL3 tensor " + name + " extends past section exl3";
                return false;
            }
            r.k2 = k2;
            r.n_parts = n_parts;
            has_exl3 = true;
            p.has_stq = true;          // dense trellis present
            p.has_stq_trunk = true;    // dense EXL3 tensors are trunk matrices (blk.<l>.* / output.weight)
        }
        r.offset = sec->offset + t.get("offset")->u64();
        p.tensors.emplace(name, std::move(r));
    }
    p.drafter_blas = true;
    if (p.has_stq_drafter && p.geo.draft.layers > 0) {
        bool all_ctx_stq = true;
        int n_tmp = 0;
        for (int j = 0; all_ctx_stq && j < kTaps; ++j) {
            const TensorRef* t = p.find("dflash.fc." + std::to_string(j) + ".weight");
            all_ctx_stq = t && stq_pair_type(t->type, n_tmp);
        }
        for (int l = 0; all_ctx_stq && l < p.geo.draft.layers; ++l) {
            const std::string b = "dflash.blk." + std::to_string(l) + ".";
            const TensorRef* tk = p.find(b + "attn_k.weight");
            const TensorRef* tv = p.find(b + "attn_v.weight");
            all_ctx_stq = tk && stq_pair_type(tk->type, n_tmp) && tv && stq_pair_type(tv->type, n_tmp);
        }
        p.drafter_blas = !all_ctx_stq;
    }
    if (!text_table(p, err)) {
        err = path + ": " + err;
        return false;
    }
    if (meta.get("stq") && meta.get("exl3")) {
        err = path + ": pack carries both meta.stq and meta.exl3";
        return false;
    }
    if (has_stq_pair) {
        // STQ region meta: top-level meta.stq, or of a mixed pack meta.hybrid.regions.stq
        const Json* sm = meta.get("stq");
        if (!sm || !sm->is_object()) {
            const Json* hyb = meta.get("hybrid");
            const Json* rg = hyb && hyb->is_object() ? hyb->get("regions") : nullptr;
            if (rg && rg->is_object()) sm = rg->get("stq");
        }
        if (!sm || !sm->is_object()) {
            err = path + ": STQ pack has no meta.stq";
            return false;
        }
        auto eq = [&](const char* k, const char* want) {
            const Json* j = sm->get(k);
            return j && j->is_string() && j->s == want;
        };
        if (!eq("format", "stq dense pair1 v1") || !eq("codebook_digest", "c089b4eb") ||
            !eq("tile_order", "pair_major")) {
            err = path + ": meta.stq does not name dense pair1 / pair_major / c089b4eb";
            return false;
        }
        // The codebook name stamps the pack's window mix, and must name exactly the windows its STQ tensors hold:
        // W16 only, W18 only, or both (a W18 tensor's type id says which).
        const Json* cb = sm->get("codebook");
        if (!cb || !cb->is_string() || (cb->s != "pair1-w16-v1" && cb->s != "pair1-w18-v1" &&
                                        cb->s != "pair1-w16+w18-v1")) {
            err = path + ": meta.stq codebook is not pair1-w16-v1 / pair1-w18-v1 / pair1-w16+w18-v1";
            return false;
        }
        const char* want_cb =
            has_stq_w16 && has_stq_w18 ? "pair1-w16+w18-v1" : has_stq_w16 ? "pair1-w16-v1" : "pair1-w18-v1";
        if (cb->s != want_cb) {
            err = path + ": meta.stq codebook " + cb->s + " does not match the pack's STQ tensor windows, expected " +
                  want_cb;
            return false;
        }
        if (const Json* h = sm->get("hadamard"); !h || !h->is_number() || (int) h->num() != 128) {
            err = path + ": meta.stq.hadamard must be 128";
            return false;
        }
        std::string layout_sec = "stq.layout";
        if (const Json* ls = sm->get("layout_section"); ls && ls->is_string()) layout_sec = ls->s;
        if (!p.file.find(layout_sec)) {
            err = path + ": STQ pack has no " + layout_sec + " section";
            return false;
        }
        std::vector<uint8_t> layout;
        if (!p.file.read(layout_sec, layout, err)) return false;
        const std::string text((const char*) layout.data(), layout.size());
        std::string l_codebook, l_tile_order, l_digest, l_hadamard;
        bool l_codebook_seen = false;
        if (!stq_layout_header(text, l_codebook, l_codebook_seen, l_tile_order, l_digest, l_hadamard, err)) {
            err = path + ": " + err;
            return false;
        }
        if (!l_codebook_seen) {
            err = path + ": " + layout_sec + " header has no codebook=";
            return false;
        }
        if (l_codebook != cb->s) {
            err = path + ": " + layout_sec + " codebook " + l_codebook + " does not match meta.stq codebook " + cb->s;
            return false;
        }
        if (l_tile_order != "pair_major") {
            err = path + ": " + layout_sec + " header tile_order is not pair_major";
            return false;
        }
        if (l_digest != "c089b4eb") {
            err = path + ": " + layout_sec + " header digest is not c089b4eb";
            return false;
        }
        if (!l_hadamard.empty() && l_hadamard != "128") {
            err = path + ": " + layout_sec + " header hadamard is not 128";
            return false;
        }
    }
    if (has_exl3) {
        // dense EXL3 region meta: top-level meta.exl3, or of a mixed pack meta.hybrid.regions.exl3
        const Json* xm = meta.get("exl3");
        if (!xm || !xm->is_object()) {
            const Json* hyb = meta.get("hybrid");
            const Json* rg = hyb && hyb->is_object() ? hyb->get("regions") : nullptr;
            if (rg && rg->is_object()) xm = rg->get("exl3");
        }
        if (!xm || !xm->is_object()) {
            err = path + ": dense EXL3 pack has no meta.exl3";
            return false;
        }
        auto eq = [&](const char* k, const char* want) {
            const Json* j = xm->get(k);
            return j && j->is_string() && j->s == want;
        };
        if (!eq("format", "exl3 dense mul1 v1") || !eq("codebook", "mul1") || !eq("tile_order", "pair_major") ||
            !eq("mult", "83dcd12d")) {
            err = path + ": meta.exl3 does not name exl3 dense mul1 v1 / mul1 / pair_major / 83dcd12d";
            return false;
        }
        if (const Json* h = xm->get("hadamard"); !h || !h->is_number() || (int) h->num() != 128) {
            err = path + ": meta.exl3.hadamard must be 128";
            return false;
        }
        std::string layout_sec = "exl3.layout";
        if (const Json* ls = xm->get("layout_section"); ls && ls->is_string()) layout_sec = ls->s;
        if (!p.file.find(layout_sec)) {
            err = path + ": dense EXL3 pack has no " + layout_sec + " section";
            return false;
        }
        std::vector<uint8_t> layout;
        if (!p.file.read(layout_sec, layout, err)) return false;
        const std::string text((const char*) layout.data(), layout.size());
        if (!exl3_layout_header(text, err)) {
            err = path + ": " + err;
            return false;
        }
    }
    return true;
}

}  // namespace basalt::models::museglimmer
