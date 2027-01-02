// tests/models/glm5next/lora_test.cpp - end-to-end GPU verification of GLM-5.3-Flash LoRA adapters, control vectors
// (add, project, decode-only), output projection edits, scratch bounds, and MTP drafter isolation on the tiny pack.
#include "basalt/adapter/adapter.hpp"
#include "basalt/core/loader.hpp"
#include "models/glm5next/forward.hpp"
#include "models/glm5next/kernels/cell_expand.hpp"
#include "models/glm5next/kernels/mla_sparse.hpp"
#include "models/glm5next/model.hpp"
#include "models/glm5next/prefill_plan.hpp"
#include "models/glm5next/session.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
namespace ad = basalt::adapter;
using namespace basalt::models::glm5next;

namespace {

int g_failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

bool file_exists(const std::string& p) {
    FILE* f = std::fopen(p.c_str(), "rb");
    if (f) { std::fclose(f); return true; }
    return false;
}

std::string fixture(const fs::path& tmp) {
    if (const char* e = std::getenv("GLM5NEXT_TINY_PACK"); e && *e && file_exists(e)) return e;
#ifdef GLM_SRC_DIR
    const fs::path out = tmp / "glm5next_runnable.basalt";
    const std::string cmd =
        "python3 '" GLM_SRC_DIR "/tools/convert/glm5next_tiny_pack.py' '" + out.string() + "' >/dev/null 2>&1";
    if (std::system(cmd.c_str()) == 0 && file_exists(out.string())) return out.string();
#endif
    return "";
}

bool have_sm120() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return false;
    for (int d = 0; d < n; ++d) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, d) != cudaSuccess) continue;
        if (prop.major == 12 && cudaSetDevice(d) == cudaSuccess) return true;
    }
    return false;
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
    std::vector<uint64_t> dims;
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
        put<uint32_t>(b, 0u);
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

std::vector<float> vals(size_t n, uint32_t seed, float amp = 0.05f) {
    std::mt19937 rng(seed);
    std::vector<float> v(n);
    for (float& x : v) x = (float) ((int) (rng() % 33) - 16) * (amp / 16.f);
    return v;
}

bool all_finite(const std::vector<float>& v) {
    for (float x : v) if (!std::isfinite(x)) return false;
    return true;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return INFINITY;
    float m = 0.f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return INFINITY;
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

bool run_seq(GlmModel& m, uint64_t adapter_id, const std::vector<int32_t>& prompt, int32_t next_tok,
             std::vector<float>& logits, std::string& err, uint64_t decode_adapter_id = UINT64_MAX) {
    const CacheDims dims = cache_dims(m.geo());
    auto sess = make_session_impl(m, dims, 256, 1, err);
    if (!sess) return false;
    sess->set_adapter(adapter_id);
    if (!prompt.empty()) {
        basalt::model::PrefillRequest pr;
        pr.tokens = prompt.data();
        pr.n_tokens = (int) prompt.size();
        pr.total_tokens = (int) prompt.size();
        auto r = sess->prefill_chunk(pr);
        if (!r.ok()) { err = r.message; return false; }
        sess->end_prompt();
    }
    if (decode_adapter_id != UINT64_MAX) sess->set_adapter(decode_adapter_id);
    int32_t pick = -1;
    basalt::model::DecodeRequest dr;
    dr.tokens = &next_tok;
    dr.n_tokens = 1;
    dr.pos = (int64_t) prompt.size();
    dr.next_token = &pick;
    auto r = sess->decode_window(dr);
    if (!r.ok()) { err = r.message; return false; }
    logits.resize((size_t) m.geo().n_vocab);
    r = sess->copy_logits(0, logits.data());
    if (!r.ok()) { err = r.message; return false; }
    return true;
}

bool load_model(GlmModel& m, const std::string& path, const std::vector<ad::Named>& adapters, bool draft,
                std::vector<std::unique_ptr<basalt::model::ModelSession>>& sessions, std::string& err) {
    basalt::core::LoadPlan reads;
    basalt::model::LoadRequest req;
    req.paths = {path};
    req.max_context = 256;
    req.diag_tier_frozen = true;
    req.adapters = adapters;
    if (draft) { req.spec = 2; req.draft = true; }
    auto r = m.plan(req, reads, sessions);
    if (!r.ok()) { err = r.message; return false; }
    basalt::core::Loader loader;
    if (!loader.run(reads, err)) return false;
    r = m.attach(req, sessions);
    if (!r.ok()) { err = r.message; return false; }
    return true;
}

}  // namespace

int main() {
    if (!have_sm120()) {
        std::printf("SKIP: no sm_120 device\n");
        return 77;
    }
    const fs::path tmp = fs::temp_directory_path() / ("glm5next_lora_gpu_" + std::to_string(std::random_device{}()));
    fs::create_directories(tmp);
    const auto cleanup = [&]() {
        std::error_code ec;
        fs::remove_all(tmp, ec);
    };
    const std::string path = fixture(tmp);
    if (path.empty()) {
        cleanup();
        std::printf("SKIP: no runnable tiny pack\n");
        return 77;
    }

    // 1. Plain base model
    GlmModel base_m;
    std::vector<std::unique_ptr<basalt::model::ModelSession>> base_ss;
    std::string err;
    if (!load_model(base_m, path, {}, false, base_ss, err)) {
        std::printf("FAIL: base load: %s\n", err.c_str());
        cleanup();
        return 1;
    }
    const Geometry& g = base_m.geo();
    const int E = g.n_embd, V = g.n_vocab, nH = g.n_head, HD = g.kda_head_dim, D = nH * HD;
    const int SH = g.shared_ffn() * g.n_shared;
    const std::vector<int32_t> prompt = {0, 1 % V, 2 % V, 1 % V, 0, 2 % V, 1 % V, 0, 2 % V, 1 % V};
    const int32_t tok = 2 % V;
    std::vector<float> base_logits;
    err.clear();
    const bool ok_base = run_seq(base_m, 0, prompt, tok, base_logits, err) &&
                         base_logits.size() == (size_t) V && all_finite(base_logits);
    check(ok_base, "base model prefill + decode finite" + (err.empty() ? "" : ": " + err));
    if (!ok_base) {
        cleanup();
        std::printf("FAILED\n");
        return 1;
    }

    // 2. Build matching GGUF + PEFT LoRAs covering every place kind, plus head-only linear test & control vectors
    const int R = 4;
    std::vector<Tensor> g_ts, p_ts;
    uint32_t seed = 100;
    auto add_pair = [&](const std::string& gname, const std::string& pname, int in, int out, bool embed = false) {
        const auto a = vals((size_t) R * in, seed++);
        const auto b = vals((size_t) out * R, seed++);
        if (embed) {
            // llama.cpp GGUF embedding layout: lora_a has GGUF dims {R, in} with transposed [in][R] data
            std::vector<float> a_t((size_t) in * R);
            for (int r = 0; r < R; ++r)
                for (int j = 0; j < in; ++j) a_t[(size_t) j * R + r] = a[(size_t) r * in + j];
            g_ts.push_back({gname + ".lora_a", {(uint64_t) R, (uint64_t) in}, a_t});
        } else {
            g_ts.push_back({gname + ".lora_a", {(uint64_t) in, (uint64_t) R}, a});
        }
        g_ts.push_back({gname + ".lora_b", {(uint64_t) R, (uint64_t) out}, b});
        if (!pname.empty()) {
            const std::string sfx_a = embed ? ".lora_embedding_A" : ".lora_A.weight";
            const std::string sfx_b = embed ? ".lora_embedding_B" : ".lora_B.weight";
            p_ts.push_back({"base_model.model.model.language_model." + pname + sfx_a, {(uint64_t) R, (uint64_t) in}, a});
            p_ts.push_back({"base_model.model.model.language_model." + pname + sfx_b, {(uint64_t) out, (uint64_t) R}, b});
        }
    };
    for (int l = 0; l < g.n_model_layers(); ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        const std::string h = "layers." + std::to_string(l) + ".";
        if (g.is_mla(l)) {
            add_pair(b + "attn_q_a.weight", h + "self_attn.q_a_proj", E, g.q_lora);
            add_pair(b + "attn_kv_a_mqa.weight", h + "self_attn.kv_a_proj_with_mqa", E, g.kv_lora);
            add_pair(b + "attn_q_b.weight", h + "self_attn.q_b_proj", g.q_lora, nH * g.qk_dim);
            add_pair(b + "attn_output.weight", h + "self_attn.o_proj", nH * g.v_dim, E);
        } else {
            add_pair(b + "attn_q.weight", h + "linear_attn.q_proj", E, D);
            add_pair(b + "attn_k.weight", h + "self_attn.k_proj", E, D);
            add_pair(b + "attn_v.weight", h + "linear_attn.v_proj", E, D);
            add_pair(b + "ssm_f_a.weight", h + "self_attn.forget_gate.f_a_proj", E, HD);
            add_pair(b + "ssm_g_a.weight", h + "linear_attn.g_a_proj", E, HD);
            add_pair(b + "ssm_beta.weight", h + "linear_attn.b_proj", E, nH);
            add_pair(b + "ssm_f_b.weight", h + "linear_attn.forget_gate.f_b_proj", HD, D);
            add_pair(b + "ssm_g_b.weight", h + "self_attn.g_b_proj", HD, D);
            add_pair(b + "attn_output.weight", h + "linear_attn.o_proj", D, E);
        }
        if (l < g.leading_dense) {
            add_pair(b + "ffn_gate.weight", h + "mlp.gate_proj", E, g.n_ff);
            add_pair(b + "ffn_up.weight", h + "mlp.up_proj", E, g.n_ff);
            add_pair(b + "ffn_down.weight", h + "mlp.down_proj", g.n_ff, E);
        } else if (SH > 0) {
            add_pair(b + "ffn_gate_shexp.weight", h + "mlp.shared_experts.gate_proj", E, SH);
            add_pair(b + "ffn_up_shexp.weight", h + "mlp.shared_experts.up_proj", E, SH);
            add_pair(b + "ffn_down_shexp.weight", h + "mlp.shared_experts.down_proj", SH, E);
        }
    }
    add_pair("output.weight", "lm_head", E, V);
    add_pair("token_embd.weight", "embed_tokens", V, E, /*embed=*/true);

    const fs::path gguf_path = tmp / "full.gguf";
    write_file(gguf_path, make_gguf(g_ts, {{"general.architecture", "glm5-next"},
                                           {"general.type", "adapter"},
                                           {"adapter.type", "lora"}}, (float) R));
    const fs::path peft_dir = tmp / "full_peft";
    write_file(peft_dir / "adapter_config.json", "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":4.0}");
    write_file(peft_dir / "adapter_model.safetensors", make_safetensors(p_ts));

    // Head-only LoRA for exact linearity check
    const fs::path head_path = tmp / "head.gguf";
    write_file(head_path, make_gguf({
        {"output.weight.lora_a", {(uint64_t) E, (uint64_t) R}, vals((size_t) R * E, 777, 0.2f)},
        {"output.weight.lora_b", {(uint64_t) R, (uint64_t) V}, vals((size_t) V * R, 778, 0.2f)},
    }, {{"general.architecture", "glm5-next"}, {"general.type", "adapter"}, {"adapter.type", "lora"}}, (float) R));

    // Output projection edits (.output -> OutAfter on both KDA and MLA, DownAfter on dense and MoE shared expert)
    const fs::path edit_path = tmp / "edit.gguf";
    std::vector<Tensor> e_ts = {
        {"blk.0.attn_output.output.lora_a", {(uint64_t) E, (uint64_t) R}, vals((size_t) R * E, 801, 0.1f)},
        {"blk.0.attn_output.output.lora_b", {(uint64_t) R, (uint64_t) E}, vals((size_t) E * R, 802, 0.1f)},
        {"blk.0.ffn_down.output.lora_a", {(uint64_t) E, (uint64_t) R}, vals((size_t) R * E, 803, 0.1f)},
        {"blk.0.ffn_down.output.lora_b", {(uint64_t) R, (uint64_t) E}, vals((size_t) E * R, 804, 0.1f)},
    };
    for (int l = 0; l < g.n_model_layers(); ++l) {
        if (g.is_mla(l)) {
            const std::string pfx = "blk." + std::to_string(l) + ".attn_output.output";
            e_ts.push_back({pfx + ".lora_a", {(uint64_t) E, (uint64_t) R}, vals((size_t) R * E, 807, 0.1f)});
            e_ts.push_back({pfx + ".lora_b", {(uint64_t) R, (uint64_t) E}, vals((size_t) E * R, 808, 0.1f)});
            break;
        }
    }
    if (g.n_model_layers() > g.leading_dense && SH > 0) {
        const std::string pfx = "blk." + std::to_string(g.leading_dense) + ".ffn_down_shexp.output";
        e_ts.push_back({pfx + ".lora_a", {(uint64_t) E, (uint64_t) R}, vals((size_t) R * E, 805, 0.1f)});
        e_ts.push_back({pfx + ".lora_b", {(uint64_t) R, (uint64_t) E}, vals((size_t) E * R, 806, 0.1f)});
    }
    write_file(edit_path, make_gguf(e_ts, {{"general.architecture", "glm5-next"},
                                           {"general.type", "adapter"},
                                           {"adapter.type", "lora"}}, (float) R));

    // Control vector GGUF
    const fs::path cvec_path = tmp / "cvec.gguf";
    std::vector<float> dir0((size_t) E, 0.f);
    dir0[0] = 1.f;
    write_file(cvec_path, make_gguf({{"direction.0", {(uint64_t) E}, dir0}},
                                    {{"general.architecture", "controlvector"}}));

    // 3. Load one model with all adapters + drafter enabled
    GlmModel ad_m;
    std::vector<std::unique_ptr<basalt::model::ModelSession>> ad_ss;
    const std::vector<ad::Named> named = {
        {"gguf", {{gguf_path.string(), 1.f, -1, -1, ""}}, false},
        {"peft", {{peft_dir.string(), 1.f, -1, -1, ""}}, false},
        {"head1", {{head_path.string(), 1.f, -1, -1, ""}}, false},
        {"head2", {{head_path.string(), 2.f, -1, -1, ""}}, false},
        {"edit", {{edit_path.string(), 1.f, -1, -1, ""}}, false},
        {"cvec_add", {{cvec_path.string(), 0.25f, -1, -1, "add"}}, true},
        {"cvec_proj", {{cvec_path.string(), 0.5f, -1, -1, "project"}}, false},
    };
    check(load_model(ad_m, path, named, /*draft=*/true, ad_ss, err),
          "adapted model loads all 7 adapters + drafter" + (err.empty() ? "" : ": " + err));
    if (ad_ss.empty()) { cleanup(); return 1; }

    bool known = false;
    const uint64_t id_gguf = ad_ss[0]->adapter_id("gguf", known);
    check(known && id_gguf != 0 && !ad_ss[0]->adapter_decode_only(id_gguf), "gguf adapter id valid");
    const uint64_t id_peft = ad_ss[0]->adapter_id("peft", known);
    check(known && id_peft == id_gguf, "identical GGUF and PEFT adapters produce the same content hash id");
    const uint64_t id_h1 = ad_ss[0]->adapter_id("head1", known);
    check(known && id_h1 != 0 && id_h1 != id_gguf, "head1 adapter id valid and distinct");
    const uint64_t id_h2 = ad_ss[0]->adapter_id("head2", known);
    check(known && id_h2 != 0 && id_h2 != id_h1, "head2 adapter id valid and distinct from head1");
    const uint64_t id_edit = ad_ss[0]->adapter_id("edit", known);
    check(known && id_edit != 0, "edit adapter id valid");
    const uint64_t id_add = ad_ss[0]->adapter_id("cvec_add", known);
    check(known && ad_ss[0]->adapter_decode_only(id_add), "cvec_add reports decode_only=true");
    const uint64_t id_proj = ad_ss[0]->adapter_id("cvec_proj", known);
    check(known && !ad_ss[0]->adapter_decode_only(id_proj), "cvec_proj reports decode_only=false");

    // 3a. Base bit-identity with adapters loaded
    std::vector<float> ad_base_logits;
    err.clear();
    check(run_seq(ad_m, 0, prompt, tok, ad_base_logits, err) &&
              ad_base_logits.size() == (size_t) V && ad_base_logits == base_logits,
          "set_adapter(0) on adapted model is bit-identical to plain model");

    // 3b. Full GGUF vs independent PEFT model parity (separate model avoids content-hash slot aliasing in by_id)
    std::vector<float> gguf_logits, peft_logits;
    err.clear();
    const bool ok_gguf = run_seq(ad_m, id_gguf, prompt, tok, gguf_logits, err) &&
                         gguf_logits.size() == (size_t) V && all_finite(gguf_logits);
    check(ok_gguf, "full GGUF LoRA finite");
    bool ok_peft = false;
    {
        GlmModel peft_m;
        std::vector<std::unique_ptr<basalt::model::ModelSession>> peft_ss;
        err.clear();
        const bool ok_p = load_model(peft_m, path, {{"peft", {{peft_dir.string(), 1.f, -1, -1, ""}}, false}},
                                     false, peft_ss, err);
        bool pk = false;
        const uint64_t pid = ok_p && !peft_ss.empty() ? peft_ss[0]->adapter_id("peft", pk) : 0;
        ok_peft = ok_p && pk && pid == id_gguf && run_seq(peft_m, pid, prompt, tok, peft_logits, err) &&
                  peft_logits.size() == (size_t) V && all_finite(peft_logits);
        check(ok_peft, "independent PEFT model loads and runs cleanly");
    }
    const float d_gguf = ok_gguf ? max_abs_diff(gguf_logits, base_logits) : 0.f;
    check(ok_gguf && std::isfinite(d_gguf) && d_gguf > 1e-4f, "full LoRA changes logits");
    check(ok_gguf && ok_peft && max_abs_diff(gguf_logits, peft_logits) < 1e-5f,
          "GGUF and independent PEFT LoRAs produce matching logits");

    // 3c. Output-head LoRA exact linearity: delta(2x) == 2 * delta(1x)
    std::vector<float> h1_logits, h2_logits;
    err.clear();
    const bool ok_h = run_seq(ad_m, id_h1, prompt, tok, h1_logits, err) &&
                      run_seq(ad_m, id_h2, prompt, tok, h2_logits, err) &&
                      base_logits.size() == (size_t) V && all_finite(base_logits) &&
                      h1_logits.size() == (size_t) V && h2_logits.size() == (size_t) V &&
                      all_finite(h1_logits) && all_finite(h2_logits);
    check(ok_h, "head1 and head2 LoRAs run with finite logits");
    float max_lin_err = 0.f, max_h1_delta = 0.f;
    if (ok_h) {
        for (int i = 0; i < V; ++i) {
            const float d1 = h1_logits[(size_t) i] - base_logits[(size_t) i];
            const float d2 = h2_logits[(size_t) i] - base_logits[(size_t) i];
            max_h1_delta = std::max(max_h1_delta, std::fabs(d1));
            max_lin_err = std::max(max_lin_err, std::fabs(d2 - 2.f * d1));
        }
    }
    check(ok_h && std::isfinite(max_h1_delta) && std::isfinite(max_lin_err) &&
              max_h1_delta > 1e-4f && max_lin_err < 1e-4f,
          "head LoRA delta scales linearly with scale");

    // 3d. Output projection edits (OutAfter / DownAfter) + control vectors (decode-only add + project)
    std::vector<float> edit_logits, add_logits, proj_logits;
    err.clear();
    const bool ok_edit = run_seq(ad_m, id_edit, prompt, tok, edit_logits, err) &&
                         edit_logits.size() == (size_t) V && all_finite(edit_logits);
    const float d_edit = ok_edit ? max_abs_diff(edit_logits, base_logits) : 0.f;
    check(ok_edit && std::isfinite(d_edit) && d_edit > 1e-5f,
          "output projection edits (KDA+MLA OutAfter, dense+MoE DownAfter) apply cleanly");
    err.clear();
    const bool ok_add = run_seq(ad_m, 0, prompt, tok, add_logits, err, id_add) &&
                        add_logits.size() == (size_t) V && all_finite(add_logits);
    const float d_add = ok_add ? max_abs_diff(add_logits, base_logits) : 0.f;
    check(ok_add && std::isfinite(d_add) && d_add > 1e-5f,
          "decode-only control vector (mode=add) steers decode");
    err.clear();
    const bool ok_proj = run_seq(ad_m, id_proj, prompt, tok, proj_logits, err) &&
                         proj_logits.size() == (size_t) V && all_finite(proj_logits);
    const float d_proj = ok_proj ? max_abs_diff(proj_logits, base_logits) : 0.f;
    check(ok_proj && std::isfinite(d_proj) && d_proj > 1e-5f,
          "control vector (mode=project) steers forward pass");

    // 3d2. Rank-0-only control-vector model exercises adapter_rank = std::max(1, bank_.max_rank())
    {
        GlmModel cvec_m;
        std::vector<std::unique_ptr<basalt::model::ModelSession>> cvec_ss;
        std::vector<float> solo_add_logits;
        err.clear();
        const bool ok_c = load_model(cvec_m, path, {{"cvec_add", {{cvec_path.string(), 0.25f, -1, -1, "add"}}, true}},
                                     false, cvec_ss, err);
        bool ck_id = false;
        const uint64_t cid = ok_c && !cvec_ss.empty() ? cvec_ss[0]->adapter_id("cvec_add", ck_id) : 0;
        check(ok_c && ck_id && ok_add && cvec_m.geo().adapter_rank == 1 &&
                  run_seq(cvec_m, 0, prompt, tok, solo_add_logits, err, cid) &&
                  solo_add_logits.size() == (size_t) V && all_finite(solo_add_logits) &&
                  solo_add_logits == add_logits,
              "rank-0-only control-vector model sets adapter_rank=1 and matches multi-adapter output");
    }

    // 3e. Scratch bound check on adapted session (BEFORE end_prompt releases wide scratch) + MTP drafter isolation
    auto* sess = static_cast<GlmSession*>(ad_ss[0].get());
    sess->set_adapter(id_gguf);
    basalt::model::PrefillRequest pr;
    pr.tokens = prompt.data();
    pr.n_tokens = (int) prompt.size();
    pr.total_tokens = (int) prompt.size();
    check(sess->prefill_chunk(pr).ok(), "adapted session prefills with drafter enabled");
    std::string ferr;
    auto* fwd = sess->forward(ferr);
    check(fwd != nullptr, "adapted session builds forward pass");
    if (fwd) {
        const uint64_t n_pool = sess->context() / (uint64_t) ad_m.geo().kpool;
        const int n_top = std::max(1, std::min((int) n_pool, ad_m.geo().idx_top_k / ad_m.geo().kpool));
        const int n_sel = cell_expand_n_sel(ad_m.geo().kpool, n_top, true);
        const uint64_t bound =
            prefillp::window_units(ad_m.geo(), sess->context(), fwd->window_cap()) +
            mla_sparse_workspace_floats(std::min(fwd->window_cap(), prefillp::kMlaRows), ad_m.geo().n_head, n_sel) +
            prefillp::kda_units(ad_m.geo(), fwd->window_cap());
        check(fwd->window_cap() > 0 && fwd->scratch_units() <= bound && fwd->scratch_units() * 2 > bound,
              "adapted forward scratch stays tightly inside prefill plan bound");
    }
    sess->end_prompt();

    // 3f. Multi-row drafted window (logit_rows > 1) with head LoRA matches single-row decode on the last row.
    {
        std::string we;
        auto sw = make_session_impl(ad_m, cache_dims(ad_m.geo()), 256, 1, we);
        bool ok_w = sw != nullptr;
        std::vector<float> multi_last(V, 0.f), single_last(V, 0.f);
        if (ok_w) {
            sw->set_adapter(id_h1);
            const std::vector<int32_t> p2(prompt.begin(), prompt.end() - 1);
            basalt::model::PrefillRequest pr2;
            pr2.tokens = p2.data();
            pr2.n_tokens = (int) p2.size();
            pr2.total_tokens = (int) p2.size();
            ok_w = sw->prefill_chunk(pr2).ok();
            sw->end_prompt();
            const int32_t wtoks[2] = {prompt.back(), tok};
            int32_t rtoks[2] = {-1, -1};
            int32_t next_id = -1;
            basalt::model::DecodeRequest dr;
            dr.tokens = wtoks;
            dr.n_tokens = 2;
            dr.pos = (int64_t) p2.size();
            dr.row_tokens = rtoks;
            dr.logits = multi_last.data();
            dr.next_token = &next_id;
            ok_w = ok_w && sw->decode_window(dr).ok() && rtoks[0] >= 0 && rtoks[1] == next_id;
        }
        const bool ok_m = ok_w && run_seq(ad_m, 0, prompt, tok, single_last, we, id_h1) &&
                          single_last.size() == (size_t) V && all_finite(multi_last) && all_finite(single_last);
        const double d_multi = ok_m ? (double) max_abs_diff(multi_last, single_last) : 1e9;
        check(ok_m && std::isfinite(d_multi) && d_multi < 5e-3,
              "multi-row (logit_rows=2) head-LoRA decode matches single-row head-LoRA logits");
    }

    check(sess->max_window() >= 2, "adapted session enables MTP drafter (max_window >= 2)");
    if (sess->max_window() >= 2) {
        // Verify MTP drafter isolation: drafting after identical base prefill gives identical draft id & confidence
        // whether adapter is 0 (base) or id_h1 (head-only LoRA, which must not affect draft()'s output.weight) or
        // switched to id_gguf right before draft_begin (must not affect draft()'s embed/mla/mlp/output).
        auto draft_with = [&](uint64_t pre_ad, uint64_t draft_ad, int32_t& id_out, float& conf_out) -> bool {
            std::string de;
            auto s = make_session_impl(ad_m, cache_dims(ad_m.geo()), 256, 1, de);
            if (!s) return false;
            s->set_adapter(pre_ad);
            if (!s->prefill_chunk(pr).ok()) return false;
            s->end_prompt();
            s->set_adapter(draft_ad);
            if (!s->draft_begin(tok, (int64_t) prompt.size(), 1).ok()) return false;
            int dn = 0;
            basalt::model::ModelSession::DraftNeed need{};
            return s->draft_end(&id_out, &conf_out, 1, dn, need).ok() && dn == 1;
        };
        int32_t d_base = -1, d_h1 = -1, d_gguf = -1;
        float c_base = 0.f, c_h1 = 0.f, c_gguf = 0.f;
        const bool ok_d = draft_with(0, 0, d_base, c_base) &&
                          draft_with(0, id_h1, d_h1, c_h1) &&
                          draft_with(0, id_gguf, d_gguf, c_gguf);
        check(ok_d && d_base == d_h1 && std::memcmp(&c_base, &c_h1, sizeof(float)) == 0 &&
                  d_base == d_gguf && std::memcmp(&c_base, &c_gguf, sizeof(float)) == 0,
              "MTP drafter output is bit-identical regardless of active adapter");
    }

    cleanup();
    std::printf("%s\n", g_failures ? "FAILED" : "all passed");
    return g_failures ? 1 : 0;
}
