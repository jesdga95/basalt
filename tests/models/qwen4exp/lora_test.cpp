#include "basalt/models/qwen4exp/decode/lora.hpp"

#include "basalt/artifact/dequant.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/platform/file.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>

using namespace basalt::models::qwen4exp;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

basalt::core::ModelGeometry make_a3b_geometry() {
    basalt::core::ModelGeometry g;
    g.n_layers = 40;
    g.qsa_interval = 4;
    g.n_embd = 2048;
    g.ssm_state_size = 128;
    g.ssm_k_heads = 16;
    g.ssm_v_heads = 32;
    g.ssm_d_conv = 4;
    g.ssm_conv_channels = 8192;
    g.ssm_value_dim = 4096;
    g.n_head = 16;
    g.n_head_kv = 2;
    g.head_dim = 256;
    g.idx_q_heads = 4;
    g.idx_key_dim = 128;
    g.idx_top_k = 2048;
    g.idx_block = 4;
    g.n_rot = 64;
    g.hc = 4;
    g.hc_lr = 256;
    g.n_expert = 256;
    g.n_ff = 512;
    g.n_expert_used = 8;
    g.ple_layer = 1;
    g.ple_dim = 128;
    return g;
}

basalt::core::ModelGeometry make_tiny_geometry() {
    basalt::core::ModelGeometry g;
    g.n_layers = 4;
    g.qsa_interval = 4;
    g.n_embd = 256;
    g.ssm_state_size = 64;
    g.ssm_k_heads = 2;
    g.ssm_v_heads = 4;
    g.ssm_d_conv = 4;
    g.ssm_conv_channels = 512;   // 2*2*64 + 4*64 = 512
    g.ssm_value_dim = 256;       // 4*64
    g.n_head = 2;
    g.n_head_kv = 1;
    g.head_dim = 128;
    g.idx_q_heads = 2;
    g.idx_key_dim = 64;
    g.hc = 4;
    g.hc_lr = 64;
    g.n_expert = 4;
    g.n_ff = 256;
    g.n_expert_used = 2;
    return g;
}

struct StEntrySpec {
    std::string key;
    LoraDtype dtype;
    int64_t rows;
    int64_t cols;
    std::vector<float> values;
};

bool write_bytes(const std::string& path, const void* data, size_t n) {
    std::FILE* f = basalt::platform::open_file_utf8(path, "wb");
    if (f == nullptr) return false;
    const size_t wrote = n > 0 ? std::fwrite(data, 1, n, f) : 0;
    std::fclose(f);
    return wrote == n;
}

bool write_synthetic_adapter(const std::string& dir, const std::string& config_json,
                             const std::vector<StEntrySpec>& entries) {
    if (!basalt::platform::make_dirs(dir)) return false;
    if (!write_bytes(dir + "/adapter_config.json", config_json.data(), config_json.size())) return false;

    std::string header = "{";
    uint64_t offset = 0;
    std::vector<uint8_t> payload;
    for (size_t i = 0; i < entries.size(); ++i) {
        const StEntrySpec& e = entries[i];
        const size_t eb = e.dtype == LoraDtype::F32 ? 4 : 2;
        const uint64_t n_elems = (uint64_t) e.rows * (uint64_t) e.cols;
        const uint64_t bytes = n_elems * (uint64_t) eb;
        const char* dname = e.dtype == LoraDtype::BF16 ? "BF16" : e.dtype == LoraDtype::F16 ? "F16" : "F32";
        if (i > 0) header += ",";
        header += "\"" + e.key + "\":{\"dtype\":\"" + dname + "\",\"shape\":[" +
                  std::to_string((long long) e.rows) + "," + std::to_string((long long) e.cols) +
                  "],\"data_offsets\":[" + std::to_string((unsigned long long) offset) + "," +
                  std::to_string((unsigned long long) (offset + bytes)) + "]}";
        offset += bytes;
        const size_t cur = payload.size();
        payload.resize(cur + (size_t) bytes);
        for (size_t j = 0; j < (size_t) n_elems; ++j) {
            const float v = e.values[j];
            if (e.dtype == LoraDtype::BF16) {
                const uint16_t b = basalt::kernels::bf16_from_f32(v);
                payload[cur + j * 2 + 0] = (uint8_t) (b & 0xFFu);
                payload[cur + j * 2 + 1] = (uint8_t) ((b >> 8) & 0xFFu);
            } else if (e.dtype == LoraDtype::F16) {
                const uint16_t h = ggml_fp32_to_fp16(v);
                payload[cur + j * 2 + 0] = (uint8_t) (h & 0xFFu);
                payload[cur + j * 2 + 1] = (uint8_t) ((h >> 8) & 0xFFu);
            } else {
                std::memcpy(payload.data() + cur + j * 4, &v, 4);
            }
        }
    }
    header += "}";
    const uint64_t hlen = (uint64_t) header.size();
    std::vector<uint8_t> file_buf(8 + header.size() + payload.size());
    for (int i = 0; i < 8; ++i) file_buf[(size_t) i] = (uint8_t) ((hlen >> (8 * i)) & 0xFFu);
    std::memcpy(file_buf.data() + 8, header.data(), header.size());
    if (!payload.empty()) std::memcpy(file_buf.data() + 8 + header.size(), payload.data(), payload.size());
    return write_bytes(dir + "/adapter_model.safetensors", file_buf.data(), file_buf.size());
}

void cleanup_adapter(const std::string& dir) {
    basalt::platform::remove_file(dir + "/adapter_config.json");
    basalt::platform::remove_file(dir + "/adapter_model.safetensors");
}

void test_parse_lora_spec() {
    LoraSpec s;
    std::string err;
    check(parse_lora_spec("/tmp/my_lora", s, err) && s.dir == "/tmp/my_lora" && s.scale == 1.0f,
          "parse_lora_spec: plain path defaults scale=1");
    check(parse_lora_spec("/tmp/my_lora:0.5", s, err) && s.dir == "/tmp/my_lora" && std::fabs(s.scale - 0.5f) < 1e-6f,
          "parse_lora_spec: path:scale parses positive float");
    check(parse_lora_spec("/tmp/a:b/adapter:-0.25", s, err) && s.dir == "/tmp/a:b/adapter" &&
          std::fabs(s.scale + 0.25f) < 1e-6f, "parse_lora_spec: negative scale preserves parent colons");
    check(parse_lora_spec("/tmp/a:b/adapter", s, err) && s.dir == "/tmp/a:b/adapter" && s.scale == 1.0f,
          "parse_lora_spec: colon before path separator is treated as part of path");
    check(parse_lora_spec("C:\\weights\\lora", s, err) && s.dir == "C:\\weights\\lora" && s.scale == 1.0f,
          "parse_lora_spec: Windows drive path without scale");
    check(parse_lora_spec("C:\\weights\\lora:0.75", s, err) && s.dir == "C:\\weights\\lora" &&
          std::fabs(s.scale - 0.75f) < 1e-6f, "parse_lora_spec: Windows drive path with scale");
    check(!parse_lora_spec("", s, err), "parse_lora_spec: rejects empty string");
    check(!parse_lora_spec(":1.0", s, err), "parse_lora_spec: rejects empty dir before colon");
    check(!parse_lora_spec("/tmp/x:abc", s, err), "parse_lora_spec: rejects non-numeric scale");
    check(!parse_lora_spec("/tmp/x:nan", s, err), "parse_lora_spec: rejects NaN scale");
    check(!parse_lora_spec("/tmp/x:", s, err), "parse_lora_spec: rejects trailing empty colon");
}

void test_key_stripping_and_mapping() {
    const auto g = make_a3b_geometry();
    check(strip_peft_prefix("base_model.model.model.language_model.layers.3.self_attn.q_proj") ==
          "layers.3.self_attn.q_proj", "strip_peft_prefix: Qwen4 VL multimodal PEFT prefix");
    check(strip_peft_prefix("base_model.model.model.layers.3.self_attn.q_proj") ==
          "layers.3.self_attn.q_proj", "strip_peft_prefix: standard CausalLM PEFT prefix");
    check(strip_peft_prefix("model.language_model.layers.0.linear_attn.out_proj") ==
          "layers.0.linear_attn.out_proj", "strip_peft_prefix: model.language_model.");
    check(strip_peft_prefix("model.layers.0.mlp.shared_expert.gate_proj") ==
          "layers.0.mlp.shared_expert.gate_proj", "strip_peft_prefix: model.");

    std::string mod, aname, err;
    bool is_b = false;
    check(parse_peft_tensor_key("base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight",
                                mod, is_b, aname, err) &&
          mod == "layers.3.self_attn.q_proj" && !is_b && aname.empty(),
          "parse_peft_tensor_key: no adapter infix (.lora_A.weight)");
    check(parse_peft_tensor_key("base_model.model.model.layers.0.linear_attn.out_proj.lora_B.default.weight",
                                mod, is_b, aname, err) &&
          mod == "layers.0.linear_attn.out_proj" && is_b && aname == "default",
          "parse_peft_tensor_key: .default. infix (.lora_B.default.weight)");
    check(!parse_peft_tensor_key("base_model.model.model.layers.3.self_attn.q_proj.lora_magnitude_vector.default.weight",
                                 mod, is_b, aname, err),
          "parse_peft_tensor_key: fails closed on DoRA magnitude vector");
    check(!parse_peft_tensor_key("base_model.model.model.layers.3.self_attn.q_proj.lora_B.default.bias",
                                 mod, is_b, aname, err),
          "parse_peft_tensor_key: fails closed on bias");

    std::set<std::string> qsa_names, qsa_gdn_names, all_names;
    bool map_ok = true;
    for (int64_t l = 0; l < g.n_layers && map_ok; ++l) {
        LoraTargetInfo t;
        const std::string p = "layers." + std::to_string(l) + ".";
        if (basalt::core::is_qsa_layer(g, l)) {
            for (const char* m : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"}) {
                if (!map_peft_module(p + m, g, t, err)) { map_ok = false; break; }
                qsa_names.insert(t.gguf_name);
                qsa_gdn_names.insert(t.gguf_name);
                all_names.insert(t.gguf_name);
            }
        } else {
            for (const char* m : {"linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"}) {
                if (!map_peft_module(p + m, g, t, err)) { map_ok = false; break; }
                qsa_gdn_names.insert(t.gguf_name);
                all_names.insert(t.gguf_name);
            }
        }
        for (const char* m : {"mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj"}) {
            if (!map_peft_module(p + m, g, t, err)) { map_ok = false; break; }
            all_names.insert(t.gguf_name);
        }
    }
    check(map_ok && qsa_names.size() == 40 && qsa_gdn_names.size() == 130 && all_names.size() == 250,
          "map_peft_module: maps 40 QSA, 130 QSA+GDN, and 250 QSA+GDN+shexp dense-spine targets");

    LoraTargetInfo bad_t;
    check(!map_peft_module("layers.0.self_attn.q_proj", g, bad_t, err), "map_peft_module: rejects QSA module on GDN layer");
    check(!map_peft_module("layers.3.linear_attn.out_proj", g, bad_t, err), "map_peft_module: rejects GDN module on QSA layer");
    check(!map_peft_module("layers.0.mlp.experts.0.gate_proj", g, bad_t, err), "map_peft_module: rejects routed expert module");
    check(!map_peft_module("layers.40.self_attn.q_proj", g, bad_t, err), "map_peft_module: rejects out-of-range layer");

    basalt::core::ModelGeometry dense_g = g;
    dense_g.n_expert = 0;
    check(!map_peft_module("layers.0.mlp.shared_expert.gate_proj", dense_g, bad_t, err),
          "map_peft_module: rejects shared_expert module on dense geometry");
}

void test_gdn_permutation_roundtrip() {
    // A3B geometry: v_heads=32, k_heads=16, head=128
    const auto vrows_idx = gdn_permute_index(8192, 4096, 32, 16, 128);
    const auto zrows_idx = gdn_permute_index(4096, 0, 32, 16, 128);
    check(vrows_idx.size() == 8192 && zrows_idx.size() == 4096, "gdn_permute_index: expected A3B extents");
    bool qk_id = true;
    for (int64_t i = 0; i < 4096; ++i) if (vrows_idx[(size_t) i] != i) qk_id = false;
    check(qk_id, "gdn_permute_index: VRows preserves Q/K identity prefix [0, 4096)");

    // Check head-level block order against explicit non-involution schedule
    bool vhead_ok = true;
    for (int64_t j = 0; j < 32; ++j) {
        const int64_t want_src = (j % 16) * 2 + (j / 16);
        for (int64_t d = 0; d < 128; ++d) {
            if (zrows_idx[(size_t) (j * 128 + d)] != want_src * 128 + d ||
                vrows_idx[(size_t) (4096 + j * 128 + d)] != 4096 + want_src * 128 + d) {
                vhead_ok = false;
            }
        }
    }
    check(vhead_ok, "gdn_permute_index: A3B (v_heads=32, k_heads=16, state=128) matches (j%16)*2 + j/16");

    // Dynamic check for Flash geometry (v_heads=48, k_heads=16, head=128)
    const auto flash_idx = gdn_permute_index(10240, 4096, 48, 16, 128);
    bool flash_ok = flash_idx.size() == 10240;
    for (int64_t j = 0; j < 48 && flash_ok; ++j) {
        const int64_t want_src = (j % 16) * 3 + (j / 16);
        if (flash_idx[(size_t) (4096 + j * 128 + 7)] != 4096 + want_src * 128 + 7) flash_ok = false;
    }
    check(flash_ok, "gdn_permute_index: dynamically adapts to v_heads=48, k_heads=16 without hardcoding");

    // Round-trip inverse check: gather then inverse-gather restores [0..n-1]
    std::vector<int64_t> roundtrip(4096, -1);
    for (int64_t i = 0; i < 4096; ++i) {
        roundtrip[(size_t) zrows_idx[(size_t) i]] = zrows_idx[(size_t) i];
    }
    bool inv_ok = true;
    std::vector<int64_t> inv_idx(4096, -1);
    for (int64_t gg = 0; gg < 4096; ++gg) inv_idx[(size_t) zrows_idx[(size_t) gg]] = gg;
    for (int64_t hf = 0; hf < 4096; ++hf) {
        if (zrows_idx[(size_t) inv_idx[(size_t) hf]] != hf) inv_ok = false;
    }
    check(inv_ok, "gdn_permute_index: bijective permutation round-trips back to HF order");
}

void test_q6k_q80_merge_math_and_safetensors() {
    const auto a3b = make_a3b_geometry();
    // 1. Direct multi-threaded A3B-width Q6_K -> Q8_0 merge math check for VCols (ne0=4096, ne1=128) and VRows (ne0=2048, ne1=8192)
    struct Case {
        const char* label;
        int src_type;
        int64_t ne0;
        int64_t ne1;
        LoraPerm perm;
        float eff_scale;
    };
    const Case cases[] = {
        {"Q6_K -> Q8_0 VRows (ne0=2048, ne1=8192)", GGML_TYPE_Q6_K, 2048, 8192, LoraPerm::VRows, 2.0f},
        {"Q6_K -> Q8_0 ZRows (ne0=2048, ne1=4096)", GGML_TYPE_Q6_K, 2048, 4096, LoraPerm::ZRows, 1.25f},
        {"Q6_K -> Q8_0 VCols (ne0=4096, ne1=128)",  GGML_TYPE_Q6_K, 4096, 128,  LoraPerm::VCols, 0.75f},
        {"Q8_0 -> Q8_0 None  (ne0=2048, ne1=256)",  GGML_TYPE_Q8_0, 2048, 256,  LoraPerm::None,  2.0f},
    };
    const auto* q8_tr = ggml_get_type_traits(GGML_TYPE_Q8_0);
    for (const Case& c : cases) {
        const int64_t r = 4;
        std::vector<float> base_f((size_t) c.ne1 * (size_t) c.ne0);
        for (size_t i = 0; i < base_f.size(); ++i) {
            base_f[i] = std::sin((float) (i % 997) * 0.13f) * 0.4f;
        }
        const auto* src_tr = ggml_get_type_traits((ggml_type) c.src_type);
        const size_t src_row_b = ggml_row_size((ggml_type) c.src_type, c.ne0);
        const size_t dst_row_b = ggml_row_size(GGML_TYPE_Q8_0, c.ne0);
        std::vector<uint8_t> src_q((size_t) c.ne1 * src_row_b);
        std::vector<float> base_deq(base_f.size());
        for (int64_t row = 0; row < c.ne1; ++row) {
            src_tr->from_float_ref(base_f.data() + (size_t) row * (size_t) c.ne0,
                                   src_q.data() + (size_t) row * src_row_b, c.ne0);
            src_tr->to_float(src_q.data() + (size_t) row * src_row_b,
                             base_deq.data() + (size_t) row * (size_t) c.ne0, c.ne0);
        }
        std::vector<float> a_hf((size_t) r * (size_t) c.ne0);
        std::vector<float> b_hf((size_t) c.ne1 * (size_t) r);
        for (size_t i = 0; i < a_hf.size(); ++i) a_hf[i] = std::cos((float) (i % 509) * 0.17f) * 0.15f;
        for (size_t i = 0; i < b_hf.size(); ++i) b_hf[i] = std::sin((float) (i % 401) * 0.23f) * 0.12f;

        std::vector<uint8_t> dst_q((size_t) c.ne1 * dst_row_b);
        std::string err;
        LoraMatrixInput inp{a_hf.data(), b_hf.data(), r, c.eff_scale, c.perm};
        check(merge_quantized_to_q8_0(c.src_type, src_q.data(), c.ne0, c.ne1, {inp}, a3b, dst_q.data(), err),
              c.label);

        // Build exact FP32 reference in GGUF layout by computing HF delta then permuting dense delta rows/cols.
        std::vector<int64_t> row_idx, col_idx;
        if (c.perm == LoraPerm::VRows) row_idx = gdn_permute_index(c.ne1, 4096, a3b.ssm_v_heads, a3b.ssm_k_heads, a3b.ssm_state_size);
        else if (c.perm == LoraPerm::ZRows) row_idx = gdn_permute_index(c.ne1, 0, a3b.ssm_v_heads, a3b.ssm_k_heads, a3b.ssm_state_size);
        if (c.perm == LoraPerm::VCols) col_idx = gdn_permute_index(c.ne0, 0, a3b.ssm_v_heads, a3b.ssm_k_heads, a3b.ssm_state_size);

        double max_err = 0.0, sum_sq = 0.0;
        std::vector<float> got_row((size_t) c.ne0);
        for (int64_t row = 0; row < c.ne1; ++row) {
            q8_tr->to_float(dst_q.data() + (size_t) row * dst_row_b, got_row.data(), c.ne0);
            const int64_t hf_r = row_idx.empty() ? row : row_idx[(size_t) row];
            for (int64_t col = 0; col < c.ne0; ++col) {
                const int64_t hf_c = col_idx.empty() ? col : col_idx[(size_t) col];
                float delta = 0.0f;
                for (int64_t k = 0; k < r; ++k) {
                    delta += b_hf[(size_t) hf_r * (size_t) r + (size_t) k] *
                             a_hf[(size_t) k * (size_t) c.ne0 + (size_t) hf_c];
                }
                const float ref = base_deq[(size_t) row * (size_t) c.ne0 + (size_t) col] + c.eff_scale * delta;
                const double e = std::fabs((double) got_row[(size_t) col] - (double) ref);
                if (e > max_err) max_err = e;
                sum_sq += e * e;
            }
        }
        const double rms = std::sqrt(sum_sq / (double) ((size_t) c.ne1 * (size_t) c.ne0));
        std::printf("     %s: max_abs_err=%.6f rms_err=%.6f\n", c.label, max_err, rms);
        check(max_err < 0.01 && rms < 0.003, "merge_quantized_to_q8_0 matches FP32 reference within Q8_0 precision");
    }

    // 2. End-to-end SafeTensors + adapter_config.json (BF16/F16/F32, use_rslora, rank_pattern/alpha_pattern, stacked CLI scale)
    const auto tiny = make_tiny_geometry();
    const std::string base_tmp = basalt::platform::temp_dir() + "/basalt_lora_test";
    const std::string d1 = base_tmp + "/a1";
    const std::string d2 = base_tmp + "/a2";
    {
        // a1: QSA q_proj BF16 [512, 256] (r=2, alpha=4 -> scale 2.0 via pattern override: r=4, alpha=16 -> 4.0)
        //     GDN in_proj_qkv F16 [512, 256] (r=2, alpha=4 -> scale 2.0)
        //     GDN out_proj F32 [256, 256] (r=2, alpha=4 -> scale 2.0)
        const std::string cfg1 = R"({
            "peft_type": "LORA",
            "r": 2,
            "lora_alpha": 4,
            "use_rslora": false,
            "use_dora": false,
            "bias": "none",
            "modules_to_save": null,
            "rank_pattern": {"q_proj": 4},
            "alpha_pattern": {"layers.3.self_attn.q_proj": 16}
        })";
        const std::vector<StEntrySpec> e1 = {
            {"base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.default.weight", LoraDtype::BF16, 4, 256, std::vector<float>(4 * 256, 0.25f)},
            {"base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_B.default.weight", LoraDtype::BF16, 512, 4, std::vector<float>(512 * 4, 0.5f)},
            {"base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_A.default.weight", LoraDtype::F16, 2, 256, std::vector<float>(2 * 256, 0.125f)},
            {"base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_B.default.weight", LoraDtype::F16, 512, 2, std::vector<float>(512 * 2, 0.25f)},
            {"base_model.model.model.layers.0.linear_attn.out_proj.lora_A.default.weight", LoraDtype::F32, 2, 256, std::vector<float>(2 * 256, 0.1f)},
            {"base_model.model.model.layers.0.linear_attn.out_proj.lora_B.default.weight", LoraDtype::F32, 256, 2, std::vector<float>(256 * 2, 0.2f)},
        };
        // a2: rslora=true, r=4, lora_alpha=8 -> 8/sqrt(4)=4.0, CLI scale=0.5 -> eff_scale=2.0
        const std::string cfg2 = R"({"peft_type":"LORA","r":4,"lora_alpha":8,"use_rslora":true,"bias":"none"})";
        const std::vector<StEntrySpec> e2 = {
            {"model.layers.3.self_attn.q_proj.lora_A.weight", LoraDtype::BF16, 4, 256, std::vector<float>(4 * 256, 0.5f)},
            {"model.layers.3.self_attn.q_proj.lora_B.weight", LoraDtype::BF16, 512, 4, std::vector<float>(512 * 4, 0.5f)},
        };
        check(write_synthetic_adapter(d1, cfg1, e1) && write_synthetic_adapter(d2, cfg2, e2),
              "wrote synthetic BF16/F16/F32 SafeTensors adapters");

        LoraPlan plan;
        std::string err;
        const bool ok = plan.open({LoraSpec{d1, 0.5f}, LoraSpec{d2, 0.5f}}, tiny, err);
        check(ok && plan.adapters().size() == 2 && plan.target_names().size() == 3,
              "LoraPlan::open parses stacked BF16/F16/F32 + rslora + rank/alpha patterns");
        if (ok) {
            const auto& q_entry = plan.targets().at("blk.3.attn_q.weight");
            // patch 0: (16 / 4) * 0.5 = 2.0; patch 1: (8 / sqrt(4)) * 0.5 = 2.0
            check(q_entry.patches.size() == 2 &&
                  std::fabs(q_entry.patches[0].eff_scale - 2.0f) < 1e-6f &&
                  std::fabs(q_entry.patches[1].eff_scale - 2.0f) < 1e-6f,
                  "effective scales combine pattern override, use_rslora, and CLI :scale");

            // Verify read_lora_slice_fp32 + Q6_K merge end-to-end on the loaded patch slices
            std::vector<float> a0, b0, a1, b1;
            const std::string& p0 = plan.adapters()[0].safetensors_path;
            const std::string& p1 = plan.adapters()[1].safetensors_path;
            check(read_lora_slice_fp32(p0, q_entry.patches[0].a, a0, err) &&
                  read_lora_slice_fp32(p0, q_entry.patches[0].b, b0, err) &&
                  read_lora_slice_fp32(p1, q_entry.patches[1].a, a1, err) &&
                  read_lora_slice_fp32(p1, q_entry.patches[1].b, b1, err),
                  "read_lora_slice_fp32 reads stacked BF16 adapter slices");
            std::vector<uint8_t> zeros_q6k((size_t) 512 * ggml_row_size(GGML_TYPE_Q6_K, 256), 0);
            std::vector<uint8_t> out_q8((size_t) 512 * ggml_row_size(GGML_TYPE_Q8_0, 256), 0);
            const std::vector<LoraMatrixInput> stack = {
                {a0.data(), b0.data(), q_entry.patches[0].rank, q_entry.patches[0].eff_scale, LoraPerm::None},
                {a1.data(), b1.data(), q_entry.patches[1].rank, q_entry.patches[1].eff_scale, LoraPerm::None},
            };
            check(merge_quantized_to_q8_0(GGML_TYPE_Q6_K, zeros_q6k.data(), 256, 512, stack, tiny, out_q8.data(), err),
                  "stacked Q6_K -> Q8_0 merge succeeds");
            // Expected constant value: eff0 * 4 * (0.5 * 0.25) + eff1 * 4 * (0.5 * 0.5) = 2*0.5 + 2*1.0 = 3.0
            std::vector<float> row0(256);
            ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(out_q8.data(), row0.data(), 256);
            check(std::fabs(row0[0] - 3.0f) < 0.03f && std::fabs(row0[255] - 3.0f) < 0.03f,
                  "stacked BF16 delta value verified accurately in Q8_0");
        }
        cleanup_adapter(d1);
        cleanup_adapter(d2);
    }

    // 3. Fail-closed checks
    const std::string dfail = base_tmp + "/fail";
    const StEntrySpec valid_q_a{"model.layers.3.self_attn.q_proj.lora_A.weight", LoraDtype::BF16, 4, 256, std::vector<float>(4 * 256, 0.0f)};
    const StEntrySpec valid_q_b{"model.layers.3.self_attn.q_proj.lora_B.weight", LoraDtype::BF16, 512, 4, std::vector<float>(512 * 4, 0.0f)};
    const std::string good_cfg = R"({"peft_type":"LORA","r":4,"lora_alpha":8,"bias":"none"})";
    struct FailCase {
        const char* what;
        std::string cfg;
        std::vector<StEntrySpec> st;
    };
    const FailCase fails[] = {
        {"conflicting normalized rank patterns", R"({"peft_type":"LORA","r":4,"lora_alpha":8,"rank_pattern":{"model.q_proj":4,"q_proj":5}})", {valid_q_a, valid_q_b}},
        {"conflicting normalized alpha patterns", R"({"peft_type":"LORA","r":4,"lora_alpha":8,"alpha_pattern":{"model.q_proj":8,"q_proj":4}})", {valid_q_a, valid_q_b}},
        {"fail closed on use_dora=true", R"({"peft_type":"LORA","r":4,"lora_alpha":8,"use_dora":true,"bias":"none"})", {valid_q_a, valid_q_b}},
        {"fail closed on bias=lora_only", R"({"peft_type":"LORA","r":4,"lora_alpha":8,"bias":"lora_only"})", {valid_q_a, valid_q_b}},
        {"fail closed on lora_bias=true", R"({"peft_type":"LORA","r":4,"lora_alpha":8,"lora_bias":true})", {valid_q_a, valid_q_b}},
        {"fail closed on fan_in_fan_out=true", R"({"peft_type":"LORA","r":4,"lora_alpha":8,"fan_in_fan_out":true})", {valid_q_a, valid_q_b}},
        {"fail closed on modules_to_save", R"({"peft_type":"LORA","r":4,"lora_alpha":8,"modules_to_save":["embed_tokens"]})", {valid_q_a, valid_q_b}},
        {"fail closed on .bias tensor", good_cfg, {valid_q_a, valid_q_b, {"model.layers.3.self_attn.q_proj.lora_B.bias", LoraDtype::BF16, 512, 1, std::vector<float>(512, 0.0f)}}},
        {"fail closed on bad target module", good_cfg, {{"model.layers.0.mlp.experts.0.gate_proj.lora_A.weight", LoraDtype::BF16, 4, 256, std::vector<float>(4 * 256, 0.0f)}}},
        {"fail closed on unpaired lora_A", good_cfg, {valid_q_a}},
        {"fail closed on shape mismatch", good_cfg, {valid_q_a, {"model.layers.3.self_attn.q_proj.lora_B.weight", LoraDtype::BF16, 256, 4, std::vector<float>(256 * 4, 0.0f)}}},
    };
    for (const FailCase& fc : fails) {
        cleanup_adapter(dfail);
        if (!write_synthetic_adapter(dfail, fc.cfg, fc.st)) {
            check(false, fc.what);
            continue;
        }
        LoraPlan p;
        std::string err;
        const bool rejected = !p.open({LoraSpec{dfail, 1.0f}}, tiny, err) && !err.empty();
        check(rejected, fc.what);
        cleanup_adapter(dfail);
    }
}

int dump_gdn_index() {
    const auto g = make_a3b_geometry();
    const auto vrows = gdn_permute_index(g.ssm_conv_channels, 2 * g.ssm_k_heads * g.ssm_state_size,
                                         g.ssm_v_heads, g.ssm_k_heads, g.ssm_state_size);
    const auto zrows = gdn_permute_index(g.ssm_value_dim, 0, g.ssm_v_heads, g.ssm_k_heads, g.ssm_state_size);
    std::printf("{\"vrows\":[");
    for (size_t i = 0; i < vrows.size(); ++i) std::printf("%s%lld", i ? "," : "", (long long) vrows[i]);
    std::printf("],\"zrows\":[");
    for (size_t i = 0; i < zrows.size(); ++i) std::printf("%s%lld", i ? "," : "", (long long) zrows[i]);
    std::printf("]}\n");
    return 0;
}

void test_bf16_source_and_invalid_geometry() {
    auto g = make_a3b_geometry();
    std::string err;
    // Two BF16 rows of 1.0, with different rank-one updates.
    uint16_t src[64];
    for (auto& x : src) x = 0x3f80;
    float a[32], b[] = {2, -4};
    for (auto& x : a) x = 1.0f;
    uint8_t dst[2 * 34]{};
    const auto* raw = reinterpret_cast<const uint8_t*>(src);
    check(merge_quantized_to_q8_0(30, raw, 32, 2, {{a, b, 1, 0.5f}}, g, dst, err), "BF16 source merge");
    float result[64];
    ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(dst, result, 64);
    bool ok = true;
    for (int i = 0; i < 64; ++i) ok &= std::abs(result[i] - (i < 32 ? 2.0f : -1.0f)) < 0.002f;
    check(ok, "BF16 source row stride and Q8_0 values");
    g.ssm_state_size = 1;
    g.ssm_v_heads = 2;
    g.ssm_k_heads = 3;
    uint8_t codes[12]{}, out[12]{};
    for (auto perm : {LoraPerm::ZRows, LoraPerm::VCols}) {
        err.clear();
        check(!merge_i8_rows(codes, 2, 2, {{a, b, 1, 1, perm}}, g, out, err) &&
              err.find("geometry") != std::string::npos, "reject non-divisible GDN heads");
    }
}

void test_dense_i8() {
    const auto g = make_a3b_geometry();
    uint8_t src[16] = {127, 1, 253, 0}, dst[16]{};
    const float scales[] = {1, 0};
    std::memcpy(src + 8, scales, 8);
    float a[] = {0, 1, 1, -1}, b[] = {1, 0};
    std::string err;
    check(merge_i8_rows(src, 4, 2, {{a,b,1,0.5f}}, g, dst, err), "dense_i8 merge");
    const uint8_t expected[] = {127, 2, 254, 0, 0, 0, 0, 0};
    check(!std::memcmp(dst, expected, 8) && !std::memcmp(dst+8, scales, 8), "ties to even and zero row");
    check(merge_i8_rows(src, 4, 2, {{a,b,1,1},{a,b,1,-1}}, g, dst, err)
          && !std::memcmp(src, dst, 16), "stacked cancellation");
    a[0] = NAN;
    check(!merge_i8_rows(src, 4, 2, {{a,b,1,1}}, g, dst, err), "reject NaN");
}

int dry_run_adapters(int argc, char** argv) {
    const auto g = make_a3b_geometry();
    std::vector<LoraSpec> specs;
    for (int i = 2; i < argc; ++i) {
        LoraSpec s;
        std::string err;
        if (!parse_lora_spec(argv[i], s, err)) {
            std::printf("FAIL: %s\n", err.c_str());
            return 1;
        }
        specs.push_back(std::move(s));
    }
    if (specs.empty()) {
        std::printf("FAIL: --dry-run needs at least one adapter dir[:scale]\n");
        return 1;
    }
    LoraPlan plan;
    std::string err;
    if (!plan.open(specs, g, err)) {
        std::printf("FAIL: %s\n", err.c_str());
        return 1;
    }
    for (const LoraAdapterInfo& a : plan.adapters()) {
        std::printf("ok   adapter=%s scale=%.4g r=%lld alpha=%.4g rslora=%d matched=%zu (qsa=%zu gdn=%zu shexp=%zu)\n",
                    a.dir.c_str(), (double) a.cli_scale, (long long) a.r, a.lora_alpha, a.use_rslora ? 1 : 0,
                    a.tensor_count, a.qsa_count, a.gdn_count, a.shexp_count);
    }
    std::printf("total_unique_gguf_targets=%zu\n", plan.target_names().size());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--dump-gdn-index") == 0) return dump_gdn_index();
    if (argc >= 2 && std::strcmp(argv[1], "--dry-run") == 0) return dry_run_adapters(argc, argv);

    test_bf16_source_and_invalid_geometry();
    test_dense_i8();
    test_parse_lora_spec();
    test_key_stripping_and_mapping();
    test_gdn_permutation_roundtrip();
    test_q6k_q80_merge_math_and_safetensors();
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
