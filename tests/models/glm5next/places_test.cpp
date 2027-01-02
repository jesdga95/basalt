// tests/models/glm5next/places_test.cpp - what an adapter may change in GLM-5.3-Flash: every place's index, shape and
// GGUF/PEFT names, reading synthetic PEFT/GGUF LoRAs, control vectors and projection edits against them, and refusing
// unsupported targets. No GPU.
#include "basalt/adapter/adapter.hpp"
#include "models/glm5next/pack.hpp"
#include "models/glm5next/places.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace ad = basalt::adapter;
namespace fs = std::filesystem;
using namespace basalt::models::glm5next;

namespace {

int g_failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

template <class V>
void put(std::string& b, V v) {
    b.append(reinterpret_cast<const char*>(&v), sizeof v);
}
void put_str(std::string& b, const std::string& s) {
    put<uint64_t>(b, s.size());
    b += s;
}

struct Tensor {
    std::string name;
    std::vector<uint64_t> dims;   // GGUF: innermost first; safetensors: outermost first
    std::vector<float> v;
};

std::string make_gguf(const std::vector<Tensor>& ts, const std::vector<std::pair<std::string, std::string>>& meta,
                      float alpha = 0.f) {
    std::string b, data;
    put<uint32_t>(b, 0x46554747u);
    put<uint32_t>(b, 3);
    put<uint64_t>(b, ts.size());
    put<uint64_t>(b, meta.size() + (alpha != 0.f));
    for (const auto& [k, v] : meta) {
        put_str(b, k);
        put<uint32_t>(b, 8);
        put_str(b, v);
    }
    if (alpha != 0.f) {
        put_str(b, "adapter.lora.alpha");
        put<uint32_t>(b, 6);
        put<float>(b, alpha);
    }
    for (const Tensor& t : ts) {
        put_str(b, t.name);
        put<uint32_t>(b, (uint32_t) t.dims.size());
        for (uint64_t d : t.dims) put<uint64_t>(b, d);
        put<uint32_t>(b, 0u);   // F32
        put<uint64_t>(b, data.size());
        data.append(reinterpret_cast<const char*>(t.v.data()), t.v.size() * sizeof(float));
        data.resize((data.size() + 31) / 32 * 32);
    }
    b.resize((b.size() + 31) / 32 * 32);
    return b + data;
}

std::string make_safetensors(const std::vector<Tensor>& ts) {
    std::string h = "{\"__metadata__\":{\"format\":\"pt\"}", data;
    for (const Tensor& t : ts) {
        const size_t bytes = t.v.size() * sizeof(float);
        h += ",\"" + t.name + "\":{\"dtype\":\"F32\",\"shape\":[";
        for (size_t i = 0; i < t.dims.size(); ++i) h += (i ? "," : "") + std::to_string(t.dims[i]);
        h += "],\"data_offsets\":[" + std::to_string(data.size()) + "," + std::to_string(data.size() + bytes) + "]}";
        data.append(reinterpret_cast<const char*>(t.v.data()), bytes);
    }
    h += "}";
    std::string b;
    put<uint64_t>(b, h.size());
    return b + h + data;
}

void write_file(const fs::path& p, const std::string& bytes) {
    fs::create_directories(p.parent_path());
    std::ofstream(p, std::ios::binary).write(bytes.data(), (std::streamsize) bytes.size());
}

std::vector<float> ramp(size_t n, float seed) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = (float) (((int) (i % 17) - 8)) * 0.125f + seed;
    return v;
}

// Reconstruct W_delta [out][in] = scale * sum_r B[r][out] * A[r][in] from loaded Factors.
std::vector<double> product(const ad::Factors& f, int in, int out) {
    std::vector<double> w((size_t) out * in, 0.0);
    const auto* a = reinterpret_cast<const float*>(f.a.data());
    const auto* b = reinterpret_cast<const float*>(f.b.data());
    for (int r = 0; r < f.rank; ++r)
        for (int o = 0; o < out; ++o)
            for (int i = 0; i < in; ++i)
                w[(size_t) o * in + i] += (double) f.scale * (double) b[(size_t) r * out + o] * (double) a[(size_t) r * in + i];
    return w;
}

// Reference W_delta [out][in] = scale * B_rowmajor[out][r] @ A_rowmajor[r][in].
std::vector<double> ref_product(const std::vector<float>& a, const std::vector<float>& b, int r, int in, int out,
                                double scale) {
    std::vector<double> w((size_t) out * in, 0.0);
    for (int o = 0; o < out; ++o)
        for (int k = 0; k < r; ++k)
            for (int i = 0; i < in; ++i)
                w[(size_t) o * in + i] += scale * (double) b[(size_t) o * r + k] * (double) a[(size_t) k * in + i];
    return w;
}

double max_diff(const std::vector<double>& a, const std::vector<double>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

const ad::Factors* find_place(const ad::Adapter& a, int place) {
    for (const ad::Factors& f : a.at)
        if (f.place == place) return &f;
    return nullptr;
}

Geometry tiny_geo() {
    Geometry g;
    g.n_layers = 4;
    g.nextn = 1;
    g.leading_dense = 1;
    g.n_embd = 32;
    g.n_vocab = 48;
    g.n_head = 4;
    g.qk_dim = 8;
    g.v_dim = 8;
    g.q_lora = 16;
    g.kv_lora = 24;
    g.kda_head_dim = 8;
    g.conv = 4;
    g.idx_heads = 2;
    g.idx_dim = 8;
    g.idx_top_k = 2;
    g.kpool = 2;
    g.n_expert = 8;
    g.n_used = 2;
    g.n_shared = 1;
    g.n_ff_exp = 16;
    g.n_ff = 64;
    g.kinds = {0, 0, 1, 1};   // layer 0: KDA dense, 1: KDA MoE, 2: MLA MoE, 3: MTP drafter
    return g;
}

Geometry real_geo() {
    Geometry g = tiny_geo();
    g.n_layers = 46;
    g.nextn = 1;
    g.leading_dense = 3;
    g.n_embd = 4096;
    g.n_vocab = 154880;
    g.n_head = 64;
    g.qk_dim = 256;
    g.v_dim = 256;
    g.q_lora = 1536;
    g.kv_lora = 512;
    g.kda_head_dim = 128;
    g.idx_heads = 32;
    g.idx_dim = 128;
    g.n_expert = 288;
    g.n_used = 8;
    g.n_shared = 1;
    g.n_ff_exp = 2048;
    g.n_ff = 12288;
    g.kinds.assign(46, 0);
    for (int l = 3; l < 46; l += 4) g.kinds[(size_t) l] = 1;
    g.kinds[45] = 1;
    return g;
}

}  // namespace

int main() {
    // 1. Place layout, names, dimensions and exclusions on both tiny and real geometries
    for (const auto& [label, g] : std::vector<std::pair<std::string, Geometry>>{{"tiny", tiny_geo()}, {"real", real_geo()}}) {
        const ad::Places p = adapter_places(g);
        check(p.archs == std::vector<std::string>{"glm5-next", "glm5next"}, label + ": arch spellings");
        check((int) p.list.size() == g.n_model_layers() * (int) At::kCount + 2,
              label + ": exact place count (excludes MTP block)");
        std::multiset<std::string> names;
        for (const ad::Place& q : p.list)
            for (const auto* from : {&q.gguf, &q.peft})
                for (const ad::Source& s : *from) names.insert(s.name);
        check(std::adjacent_find(names.begin(), names.end()) == names.end(), label + ": no duplicate names");
        const auto at = [&](int l, At a) -> const ad::Place& { return p.list[(size_t) place_of(l, a)]; };
        const int E = g.n_embd, D = g.n_head * g.kda_head_dim, SH = g.shared_ffn() * g.n_shared;
        // Layer 0: KDA + dense MLP
        check(at(0, At::Q).in == E && at(0, At::Q).out == D && at(0, At::Qa).gguf.empty(), label + ": KDA layer 0 Q");
        check(at(0, At::Fa).in == E && at(0, At::Fa).out == g.kda_head_dim &&
                  at(0, At::Fb).in == g.kda_head_dim && at(0, At::Fb).out == D,
              label + ": KDA layer 0 f_a/f_b");
        check(at(0, At::Beta).in == E && at(0, At::Beta).out == g.n_head, label + ": KDA layer 0 beta");
        check(at(0, At::Gate).in == E && at(0, At::Gate).out == g.n_ff &&
                  at(0, At::Down).in == g.n_ff && at(0, At::Down).out == E &&
                  at(0, At::DownAfter).gguf[0].name == "blk.0.ffn_down.output",
              label + ": dense lead layer 0 MLP");
        // First MLA MoE layer
        int mla_l = -1;
        for (int l = g.leading_dense; l < g.n_model_layers(); ++l)
            if (g.is_mla(l)) { mla_l = l; break; }
        check(mla_l >= 0, label + ": has sparse-MLA MoE layer");
        if (mla_l >= 0) {
            check(at(mla_l, At::Qa).in == E && at(mla_l, At::Qa).out == g.q_lora &&
                      at(mla_l, At::Kv).in == E && at(mla_l, At::Kv).out == g.kv_lora &&
                      at(mla_l, At::Qb).in == g.q_lora && at(mla_l, At::Qb).out == g.n_head * g.qk_dim &&
                      at(mla_l, At::Out).in == g.n_head * g.v_dim && at(mla_l, At::Out).out == E &&
                      at(mla_l, At::Q).gguf.empty(),
                  label + ": MLA layer projections");
            check(at(mla_l, At::Gate).in == E && at(mla_l, At::Gate).out == SH &&
                      at(mla_l, At::Down).in == SH && at(mla_l, At::Down).out == E &&
                      at(mla_l, At::DownAfter).gguf[0].name == "blk." + std::to_string(mla_l) + ".ffn_down_shexp.output",
                  label + ": MoE shared expert");
            check(at(mla_l, At::Stream).kind == ad::Place::Kind::Residual && at(mla_l, At::Stream).in == E,
                  label + ": residual stream");
        }
        // Global head and embedding
        const ad::Place& head = p.list[(size_t) head_place(g)];
        const ad::Place& emb = p.list[(size_t) embed_place(g)];
        check(head.layer == -1 && head.in == E && head.out == g.n_vocab && head.gguf[0].name == "output.weight",
              label + ": global output head");
        check(emb.layer == -1 && emb.kind == ad::Place::Kind::Embedding && emb.in == g.n_vocab && emb.out == E &&
                  emb.gguf[0].name == "token_embd.weight",
              label + ": global token embedding");
        // Exclusions
        const std::string mtp_pfx = "blk." + std::to_string(g.n_model_layers()) + ".";
        check(names.count(mtp_pfx + "attn_q_a.weight") == 0 &&
                  names.count("blk." + std::to_string(mla_l) + ".attn_k_b.weight") == 0 &&
                  names.count("blk." + std::to_string(mla_l) + ".attn_v_b.weight") == 0 &&
                  names.count("layers." + std::to_string(mla_l) + ".self_attn.kv_b_proj") == 0 &&
                  names.count("blk." + std::to_string(mla_l) + ".ffn_down_exps.weight") == 0 &&
                  names.count("blk." + std::to_string(mla_l) + ".ffn_gate_inp.weight") == 0 &&
                  names.count("blk.0.hc_attn_fn.weight") == 0 &&
                  names.count("blk." + std::to_string(mla_l) + ".indexer.attn_k.weight") == 0,
              label + ": MTP, per-head k_b/v_b, routed experts, router, mHC and indexer excluded");
    }

    // 2. End-to-end CPU reader tests on synthetic files in a temp directory
    const fs::path tmp = fs::temp_directory_path() / ("glm5next_places_test_" + std::to_string(std::random_device{}()));
    fs::create_directories(tmp);
    const Geometry g = tiny_geo();
    const ad::Places places = adapter_places(g);
    const int E = g.n_embd, D = g.n_head * g.kda_head_dim, HD = g.kda_head_dim, SH = g.shared_ffn() * g.n_shared;
    const int R = 4;

    // 2a. Synthetic PEFT directory covering KDA (self_attn, linear_attn, forget_gate), MLA, dense MLP, shared expert, head, embed
    {
        const fs::path peft_dir = tmp / "peft";
        write_file(peft_dir / "adapter_config.json", "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8.0}");
        const double scale = 8.0 / 4.0;
        const auto a_q = ramp((size_t) R * E, 0.1f), b_q = ramp((size_t) D * R, -0.2f);
        const auto a_fa = ramp((size_t) R * E, 0.2f), b_fa = ramp((size_t) HD * R, 0.1f);
        const auto a_qa = ramp((size_t) R * E, -0.1f), b_qa = ramp((size_t) g.q_lora * R, 0.3f);
        const auto a_kv = ramp((size_t) R * E, 0.15f), b_kv = ramp((size_t) g.kv_lora * R, -0.15f);
        const auto a_g0 = ramp((size_t) R * E, 0.05f), b_g0 = ramp((size_t) g.n_ff * R, 0.25f);
        const auto a_sh = ramp((size_t) R * SH, -0.05f), b_sh = ramp((size_t) E * R, 0.2f);
        const auto a_lm = ramp((size_t) R * E, 0.1f), b_lm = ramp((size_t) g.n_vocab * R, -0.1f);
        const auto a_em = ramp((size_t) R * g.n_vocab, 0.05f), b_em = ramp((size_t) E * R, 0.15f);
        const std::vector<Tensor> ts = {
            {"base_model.model.model.language_model.layers.0.linear_attn.q_proj.lora_A.weight", {(uint64_t) R, (uint64_t) E}, a_q},
            {"base_model.model.model.language_model.layers.0.linear_attn.q_proj.lora_B.weight", {(uint64_t) D, (uint64_t) R}, b_q},
            {"base_model.model.model.language_model.layers.1.self_attn.forget_gate.f_a_proj.lora_A.weight", {(uint64_t) R, (uint64_t) E}, a_fa},
            {"base_model.model.model.language_model.layers.1.self_attn.forget_gate.f_a_proj.lora_B.weight", {(uint64_t) HD, (uint64_t) R}, b_fa},
            {"base_model.model.model.language_model.layers.2.self_attn.q_a_proj.lora_A.weight", {(uint64_t) R, (uint64_t) E}, a_qa},
            {"base_model.model.model.language_model.layers.2.self_attn.q_a_proj.lora_B.weight", {(uint64_t) g.q_lora, (uint64_t) R}, b_qa},
            {"base_model.model.model.language_model.layers.2.self_attn.kv_a_proj_with_mqa.lora_A.weight", {(uint64_t) R, (uint64_t) E}, a_kv},
            {"base_model.model.model.language_model.layers.2.self_attn.kv_a_proj_with_mqa.lora_B.weight", {(uint64_t) g.kv_lora, (uint64_t) R}, b_kv},
            {"base_model.model.model.language_model.layers.0.mlp.gate_proj.lora_A.weight", {(uint64_t) R, (uint64_t) E}, a_g0},
            {"base_model.model.model.language_model.layers.0.mlp.gate_proj.lora_B.weight", {(uint64_t) g.n_ff, (uint64_t) R}, b_g0},
            {"base_model.model.model.language_model.layers.2.mlp.shared_experts.down_proj.lora_A.weight", {(uint64_t) R, (uint64_t) SH}, a_sh},
            {"base_model.model.model.language_model.layers.2.mlp.shared_experts.down_proj.lora_B.weight", {(uint64_t) E, (uint64_t) R}, b_sh},
            {"base_model.model.model.language_model.lm_head.lora_A.weight", {(uint64_t) R, (uint64_t) E}, a_lm},
            {"base_model.model.model.language_model.lm_head.lora_B.weight", {(uint64_t) g.n_vocab, (uint64_t) R}, b_lm},
            {"base_model.model.model.language_model.embed_tokens.lora_embedding_A", {(uint64_t) R, (uint64_t) g.n_vocab}, a_em},
            {"base_model.model.model.language_model.embed_tokens.lora_embedding_B", {(uint64_t) E, (uint64_t) R}, b_em},
        };
        write_file(peft_dir / "adapter_model.safetensors", make_safetensors(ts));
        ad::Adapter out;
        std::string err;
        const bool ok = ad::read({{peft_dir.string(), 1.f, -1, -1, ""}}, places,
                                 std::numeric_limits<uint64_t>::max(), out, err);
        check(ok, "PEFT directory loads cleanly" + (ok ? "" : ": " + err));
        if (ok) {
            check(out.at.size() == 8, "PEFT loaded all 8 places");
            const auto* fq = find_place(out, place_of(0, At::Q));
            const auto* ffa = find_place(out, place_of(1, At::Fa));
            const auto* fqa = find_place(out, place_of(2, At::Qa));
            const auto* fkv = find_place(out, place_of(2, At::Kv));
            const auto* fg0 = find_place(out, place_of(0, At::Gate));
            const auto* fsh = find_place(out, place_of(2, At::Down));
            const auto* flm = find_place(out, head_place(g));
            const auto* fem = find_place(out, embed_place(g));
            check(fq && max_diff(product(*fq, E, D), ref_product(a_q, b_q, R, E, D, scale)) < 1e-5, "PEFT KDA q_proj matches B@A");
            check(ffa && max_diff(product(*ffa, E, HD), ref_product(a_fa, b_fa, R, E, HD, scale)) < 1e-5, "PEFT KDA forget_gate.f_a_proj matches B@A");
            check(fqa && max_diff(product(*fqa, E, g.q_lora), ref_product(a_qa, b_qa, R, E, g.q_lora, scale)) < 1e-5, "PEFT MLA q_a_proj matches B@A");
            check(fkv && max_diff(product(*fkv, E, g.kv_lora), ref_product(a_kv, b_kv, R, E, g.kv_lora, scale)) < 1e-5, "PEFT MLA kv_a_proj_with_mqa matches B@A");
            check(fg0 && max_diff(product(*fg0, E, g.n_ff), ref_product(a_g0, b_g0, R, E, g.n_ff, scale)) < 1e-5, "PEFT dense gate_proj matches B@A");
            check(fsh && max_diff(product(*fsh, SH, E), ref_product(a_sh, b_sh, R, SH, E, scale)) < 1e-5, "PEFT shared_experts.down_proj matches B@A");
            check(flm && max_diff(product(*flm, E, g.n_vocab), ref_product(a_lm, b_lm, R, E, g.n_vocab, scale)) < 1e-5, "PEFT lm_head matches B@A");
            check(fem && max_diff(product(*fem, g.n_vocab, E), ref_product(a_em, b_em, R, g.n_vocab, E, scale)) < 1e-5, "PEFT embed_tokens matches B@A");
            std::string derr;
            check(!ad::validate_decode_only(out, places, "peft", derr), "decode-only refused on LoRA");
        }
    }

    // 2b. Synthetic GGUF LoRA (both "glm5-next" and "glm5next" arch names) + token_embd + projection edits (.output)
    for (const char* arch : {"glm5-next", "glm5next"}) {
        const fs::path p = tmp / (std::string("lora_") + arch + ".gguf");
        const auto a = ramp((size_t) R * E, 0.2f), b = ramp((size_t) D * R, -0.1f);
        const auto ao = ramp((size_t) R * E, 0.1f), bo = ramp((size_t) E * R, 0.05f);
        const auto a_em = ramp((size_t) R * g.n_vocab, 0.05f), b_em = ramp((size_t) E * R, 0.15f);
        // llama.cpp GGUF embedding layout: lora_a is [rank, vocab] (GGUF dims {R, V}, transposed [V][R])
        std::vector<float> a_em_t((size_t) g.n_vocab * R);
        for (int r = 0; r < R; ++r)
            for (int v = 0; v < g.n_vocab; ++v) a_em_t[(size_t) v * R + r] = a_em[(size_t) r * g.n_vocab + v];
        const std::vector<Tensor> ts = {
            {"blk.0.attn_q.weight.lora_a", {(uint64_t) E, (uint64_t) R}, a},
            {"blk.0.attn_q.weight.lora_b", {(uint64_t) R, (uint64_t) D}, b},
            {"token_embd.weight.lora_a", {(uint64_t) R, (uint64_t) g.n_vocab}, a_em_t},
            {"token_embd.weight.lora_b", {(uint64_t) R, (uint64_t) E}, b_em},
            {"blk.0.attn_output.output.lora_a", {(uint64_t) E, (uint64_t) R}, ao},
            {"blk.0.attn_output.output.lora_b", {(uint64_t) R, (uint64_t) E}, bo},
            {"blk.1.ffn_down_shexp.output.lora_a", {(uint64_t) E, (uint64_t) R}, ao},
            {"blk.1.ffn_down_shexp.output.lora_b", {(uint64_t) R, (uint64_t) E}, bo},
        };
        write_file(p, make_gguf(ts, {{"general.architecture", arch}, {"general.type", "adapter"}, {"adapter.type", "lora"}}, 8.f));
        ad::Adapter out;
        std::string err;
        const bool ok = ad::read({{p.string(), 1.f, -1, -1, ""}}, places,
                                 std::numeric_limits<uint64_t>::max(), out, err);
        check(ok, std::string("GGUF LoRA + embed + output edits load under arch=") + arch + (ok ? "" : ": " + err));
        if (ok) {
            const auto* fq = find_place(out, place_of(0, At::Q));
            const auto* fem = find_place(out, embed_place(g));
            const auto* foa = find_place(out, place_of(0, At::OutAfter));
            const auto* fda = find_place(out, place_of(1, At::DownAfter));
            check(fq && max_diff(product(*fq, E, D), ref_product(a, b, R, E, D, 2.0)) < 1e-5,
                  std::string("GGUF ") + arch + " attn_q matches B@A");
            check(fem && max_diff(product(*fem, g.n_vocab, E), ref_product(a_em, b_em, R, g.n_vocab, E, 2.0)) < 1e-5,
                  std::string("GGUF ") + arch + " token_embd matches B@A");
            check(foa != nullptr && fda != nullptr, std::string("GGUF ") + arch + " OutAfter and DownAfter loaded");
        }
    }

    // 2c. Control vector GGUF (mode=add and mode=project) + decode-only accepted
    {
        const fs::path p = tmp / "cvec.gguf";
        std::vector<float> d0((size_t) E, 0.f), d2((size_t) E, 0.f);
        d0[0] = 1.f;
        d2[1] = 1.f;
        write_file(p, make_gguf({{"direction.0", {(uint64_t) E}, d0}, {"direction.2", {(uint64_t) E}, d2}},
                                {{"general.architecture", "controlvector"}}));
        for (const char* m : {"add", "project"}) {
            ad::Adapter out;
            std::string err;
            const bool ok = ad::read({{p.string(), 0.5f, -1, -1, m}}, places,
                                     std::numeric_limits<uint64_t>::max(), out, err);
            check(ok && out.at.size() == 2, std::string("control vector loads in mode=") + m);
            std::string derr;
            check(ok && ad::validate_decode_only(out, places, "cvec", derr),
                  std::string("decode-only accepted for control vector mode=") + m);
        }
        // Control vector targeting the MTP block must be refused
        const fs::path p_mtp = tmp / "cvec_mtp.gguf";
        write_file(p_mtp, make_gguf({{"direction.3", {(uint64_t) E}, d0}},
                                    {{"general.architecture", "controlvector"}}));
        ad::Adapter out_mtp;
        std::string err_mtp;
        const std::vector<ad::File> mtp_files = {{p_mtp.string(), 0.5f, -1, -1, "add"}};
        const bool ok_mtp = ad::read(mtp_files, places, std::numeric_limits<uint64_t>::max(), out_mtp, err_mtp);
        check(!ok_mtp && !err_mtp.empty(), "refused: control vector on MTP block");
    }

    // 2d. Refusals: unsupported targets must fail cleanly naming the problem
    const auto expect_refused = [&](const std::string& label, const std::string& arch, const std::string& tname,
                                    int in, int out) {
        const fs::path p = tmp / ("refuse_" + label + ".gguf");
        write_file(p, make_gguf({{tname + ".lora_a", {(uint64_t) in, 2u}, ramp((size_t) 2 * in, 0.1f)},
                                 {tname + ".lora_b", {2u, (uint64_t) out}, ramp((size_t) 2 * out, 0.1f)}},
                                {{"general.architecture", arch}, {"general.type", "adapter"}, {"adapter.type", "lora"}}, 2.f));
        ad::Adapter a;
        std::string err;
        const bool ok = ad::read({{p.string(), 1.f, -1, -1, ""}}, places,
                                 std::numeric_limits<uint64_t>::max(), a, err);
        check(!ok && !err.empty(), "refused: " + label);
    };
    expect_refused("wrong_arch", "deepseek41", "blk.0.attn_q.weight", E, D);
    expect_refused("wrong_width", "glm5-next", "blk.0.attn_q.weight", E, D + 4);
    expect_refused("routed_experts", "glm5-next", "blk.1.ffn_down_exps.weight", g.n_ff_exp, E);
    expect_refused("mla_k_b", "glm5-next", "blk.2.attn_k_b.weight", g.qk_dim, g.kv_lora);
    expect_refused("indexer_k", "glm5-next", "blk.2.indexer.attn_k.weight", E, g.idx_dim);
    expect_refused("hc_fn", "glm5-next", "blk.0.hc_attn_fn.weight", E, 24);
    expect_refused("mtp_block", "glm5-next", "blk.3.attn_q_a.weight", E, g.q_lora);

    std::error_code ec;
    fs::remove_all(tmp, ec);
    std::printf("%s\n", g_failures ? "FAILED" : "all passed");
    return g_failures ? 1 : 0;
}
