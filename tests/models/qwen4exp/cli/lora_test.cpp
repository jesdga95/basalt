// tests/models/qwen4exp/cli/lora_test.cpp - the --lora loader: the adapter GGUF's tensor names and shapes, the real
// 35B-A3B geometry, and the loader's refusals, on synthetic adapter files (no model, no GPU).
//
// The loader's only GPU dependency (kernels/lora.cu) is stubbed here to record what it was handed, so this checks the
// loader itself rather than a fake device.
#include "models/qwen4exp/cli/lora.hpp"

#include "../../../core/gguf_fixture.hpp"
#include "basalt/kernels/bf16_bits.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace basalt::kernels {
std::vector<LoraItem> g_uploaded_items;
float g_uploaded_scale = 0.0f;
bool g_upload_ok = true;
bool lora_upload(std::vector<LoraItem> items, float scale, std::string& err) {
    if (!g_upload_ok) { err = "test: device upload refused"; return false; }
    g_uploaded_items = std::move(items);
    g_uploaded_scale = scale;
    return true;
}
}  // namespace basalt::kernels

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) ++failures;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("basalt-lora-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

using fixture::Tensor;
constexpr uint32_t kF32 = 0;
constexpr uint32_t kF16 = 1;

/// Overwrites the payloads fixture::write laid down with one finite (or NaN) value, leaving a truncated tensor
/// unfilled so the loader's own bounds check is what rejects it.
void fill_f32(const fs::path& p, const fixture::Written& w, const std::vector<Tensor>& ts, float v) {
    std::fstream f(p, std::ios::in | std::ios::out | std::ios::binary);
    for (size_t i = 0; i < ts.size(); ++i) {
        basalt::TensorInfo info;
        info.shape = ts[i].shape;
        info.type = ts[i].type;
        const uint64_t bytes = basalt::tensor_payload_bytes(info);
        if (w.data_start + w.offsets[i] + bytes > w.size) continue;   // truncated on purpose
        std::vector<char> buf((size_t) bytes);
        for (size_t o = 0; o + 4 <= buf.size(); o += 4) std::memcpy(&buf[o], &v, 4);
        f.seekp((std::streamoff) (w.data_start + w.offsets[i]));
        f.write(buf.data(), (std::streamsize) buf.size());
    }
}

/// The same for an F16 tensor: known half values, so the loader's BF16 conversion is checked bit for bit.
void fill_f16(const fs::path& p, const fixture::Written& w, const std::vector<Tensor>& ts,
              const std::vector<uint16_t>& halves) {
    std::fstream f(p, std::ios::in | std::ios::out | std::ios::binary);
    for (size_t i = 0; i < ts.size(); ++i) {
        basalt::TensorInfo info;
        info.shape = ts[i].shape;
        info.type = ts[i].type;
        const uint64_t bytes = basalt::tensor_payload_bytes(info);
        if (bytes == 0 || w.data_start + w.offsets[i] + bytes > w.size) continue;
        std::vector<uint16_t> buf((size_t) (bytes / 2));
        for (size_t e = 0; e < buf.size(); ++e) buf[e] = halves[e % halves.size()];
        f.seekp((std::streamoff) (w.data_start + w.offsets[i]));
        f.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize) bytes);
    }
}

/// The real 35B-A3B pack (Qwen4-35B-A3B-NVFP4.gguf): 16 query heads of 256, 2 KV heads, 32 GDN value heads of 128.
basalt::core::ModelGeometry a3b() {
    basalt::core::ModelGeometry g;
    g.n_embd = 2048;
    g.n_layers = 40;
    g.qsa_interval = 4;
    g.ssm_state_size = 128;
    g.ssm_k_heads = 16;
    g.ssm_v_heads = 32;
    g.ssm_conv_channels = 8192;
    g.ssm_value_dim = 4096;
    g.n_head = 16;
    g.n_head_kv = 2;
    g.head_dim = 256;
    g.n_ff = 512;
    return g;
}

struct Adapter {
    std::string path;
    fixture::Written written;
    std::vector<Tensor> tensors;
};

Adapter write_adapter(const fs::path& dir, const std::string& file, std::vector<Tensor> ts,
                      const std::string& arch = "qwen4exp", const std::string& kind = "adapter", uint64_t cut = 0,
                      float value = 0.0f, const std::vector<uint16_t>* halves = nullptr) {
    std::vector<fixture::Kv> kv = {
        fixture::str("general.type", kind),
        fixture::str("general.architecture", arch),
        fixture::str("adapter.type", "lora"),
        fixture::u32("adapter.lora.alpha", 16),
        fixture::str("general.name", "synthetic"),
    };
    Adapter a;
    a.tensors = std::move(ts);
    a.path = (dir / file).string();
    a.written = fixture::write(a.path, kv, a.tensors, cut);
    if (halves != nullptr) fill_f16(a.path, a.written, a.tensors, *halves);
    else fill_f32(a.path, a.written, a.tensors, value);
    return a;
}

bool load(const Adapter& a, const basalt::core::ModelGeometry& g, std::string& err, float scale = 1.0f,
          bool upload_ok = true, int64_t n_vocab = 248320) {
    basalt::models::qwen4exp::Options o;
    o.lora_files.push_back({a.path, scale});
    std::string summary;
    basalt::kernels::g_uploaded_items.clear();
    basalt::kernels::g_uploaded_scale = 0.0f;
    basalt::kernels::g_upload_ok = upload_ok;
    return basalt::models::qwen4exp::cli::load_lora(o, g, summary, err, n_vocab);
}

std::vector<Tensor> q_and_ssm() {
    return {{"blk.39.attn_q.weight.lora_a", {2048, 2}, kF32},
            {"blk.39.attn_q.weight.lora_b", {2, 8192}, kF32, 2},
            {"blk.38.ssm_out.weight.lora_a", {4096, 2}, kF32, 3},
            {"blk.38.ssm_out.weight.lora_b", {2, 2048}, kF32, 4}};
}

}  // namespace

int main() {
    using basalt::kernels::kLoraAttnK;
    using basalt::kernels::kLoraAttnOutput;
    using basalt::kernels::kLoraAttnQ;
    using basalt::kernels::kLoraAttnQkvGate;
    using basalt::kernels::kLoraAttnV;
    using basalt::kernels::kLoraFfnDownShexp;
    using basalt::kernels::kLoraFfnGateShexp;
    using basalt::kernels::kLoraFfnUpShexp;
    using basalt::kernels::kLoraOutput;
    using basalt::kernels::kLoraSsmBetaAlpha;
    using basalt::kernels::kLoraSsmOut;
    using basalt::models::qwen4exp::cli::lora_expected_dims;
    using basalt::models::qwen4exp::cli::lora_parse_name;

    int64_t layer = -1;
    int module = -99;
    bool is_a = false;

    check(lora_parse_name("blk.11.attn_q.weight.lora_a", layer, module, is_a) && layer == 11 &&
              module == kLoraAttnQ && is_a,
          "blk.11.attn_q.weight.lora_a -> layer 11, attn_q, A");
    check(lora_parse_name("blk.39.attn_output.weight.lora_b", layer, module, is_a) && layer == 39 &&
              module == kLoraAttnOutput && !is_a,
          "blk.39.attn_output.weight.lora_b -> layer 39, attn_output, B");
    check(lora_parse_name("blk.0.ssm_out.weight.lora_a", layer, module, is_a) && layer == 0 && module == kLoraSsmOut,
          "blk.0.ssm_out.weight.lora_a -> ssm_out");
    check(lora_parse_name("blk.7.attn_v.weight.lora_b", layer, module, is_a) && module == kLoraAttnV,
          "attn_v parses");
    check(lora_parse_name("blk.7.attn_k.weight.lora_b", layer, module, is_a) && module == kLoraAttnK,
          "attn_k parses");
    check(lora_parse_name("blk.0.ffn_down_shexp.weight.lora_a", layer, module, is_a) && module == kLoraFfnDownShexp,
          "ffn_down_shexp parses");
    check(lora_parse_name("blk.0.ffn_gate_shexp.weight.lora_a", layer, module, is_a) && module == kLoraFfnGateShexp,
          "ffn_gate_shexp parses");
    check(lora_parse_name("blk.0.ffn_up_shexp.weight.lora_b", layer, module, is_a) && module == kLoraFfnUpShexp,
          "ffn_up_shexp parses");
    check(lora_parse_name("blk.3.attn_qkv_gate.weight.lora_b", layer, module, is_a) && module == kLoraAttnQkvGate,
          "attn_qkv_gate parses");
    check(lora_parse_name("blk.3.ssm_beta_alpha.weight.lora_a", layer, module, is_a) && module == kLoraSsmBetaAlpha,
          "ssm_beta_alpha parses");
    check(lora_parse_name("output.weight.lora_a", layer, module, is_a) && layer == -1 && module == kLoraOutput && is_a,
          "output.weight.lora_a parses as global head");

    // parsed, but unknown target is refused: loader errors on module == -1
    check(lora_parse_name("blk.0.unknown_proj.weight.lora_a", layer, module, is_a) && module == -1,
          "unknown target parses and is refused");
    check(lora_parse_name("blk.0.output.weight.lora_a", layer, module, is_a) && module == -1,
          "blk.0.output is refused");
    check(!lora_parse_name("blk.3.attn_q.weight", layer, module, is_a), "a plain weight is not a factor");
    check(!lora_parse_name("blk.3.attn_q.weight.lora_c", layer, module, is_a), "lora_c is not a factor");
    check(!lora_parse_name("blk.x.attn_q.weight.lora_a", layer, module, is_a), "a non-numeric layer is refused");
    check(!lora_parse_name("token_embd.weight", layer, module, is_a), "a model tensor is not a factor");

    // the real 35B-A3B geometry
    const basalt::core::ModelGeometry g = a3b();
    int64_t in = 0, out = 0;
    check(lora_expected_dims(g, kLoraAttnQ, in, out) && in == 2048 && out == 8192, "attn_q is 2048 x 8192");
    check(lora_expected_dims(g, kLoraAttnK, in, out) && in == 2048 && out == 512, "attn_k is 2048 x 512");
    check(lora_expected_dims(g, kLoraAttnV, in, out) && in == 2048 && out == 512, "attn_v is 2048 x 512");
    check(lora_expected_dims(g, kLoraAttnOutput, in, out) && in == 4096 && out == 2048, "attn_output is 4096 x 2048");
    check(lora_expected_dims(g, kLoraSsmOut, in, out) && in == 4096 && out == 2048, "ssm_out is 4096 x 2048");
    check(lora_expected_dims(g, kLoraAttnQkvGate, in, out) && in == 2048 && out == 12288, "attn_qkv_gate is 2048 x 12288");
    check(lora_expected_dims(g, kLoraSsmBetaAlpha, in, out) && in == 2048 && out == 64, "ssm_beta_alpha is 2048 x 64");
    check(lora_expected_dims(g, kLoraFfnGateShexp, in, out) && in == 2048 && out == 512, "ffn_gate_shexp is 2048 x 512");
    check(lora_expected_dims(g, kLoraFfnUpShexp, in, out) && in == 2048 && out == 512, "ffn_up_shexp is 2048 x 512");
    check(lora_expected_dims(g, kLoraFfnDownShexp, in, out) && in == 512 && out == 2048, "ffn_down_shexp is 512 x 2048");
    check(lora_expected_dims(g, kLoraOutput, in, out, 248320) && in == 2048 && out == 248320, "output is 2048 x 248320");
    check(!lora_expected_dims(g, kLoraOutput, in, out, 0), "output without n_vocab has no shape");
    check(!lora_expected_dims(g, -1, in, out), "no shape for an unsupported module");

    TempDir dir;
    std::string err;

    {
        const Adapter a = write_adapter(dir.path, "qa-ssm.gguf", q_and_ssm());
        check(load(a, g, err), "a Q + ssm_out adapter loads");
        check(basalt::kernels::g_uploaded_items.size() == 2, "both factor pairs reach the device upload");
        check(basalt::kernels::g_uploaded_scale == 1.0f, "upload receives the flag scale");
        const auto& ups = basalt::kernels::g_uploaded_items;
        const auto q = std::find_if(ups.begin(), ups.end(), [](const basalt::kernels::LoraItem& it) {
            return it.module == kLoraAttnQ;
        });
        check(q != ups.end() && q->layer == 39 && q->in == 2048 && q->out == 8192 && q->scale == 8.0f,
              "attn_q's uploaded shape and per-item alpha/rank scale (16 / 2)");
    }
    {
        // mixed-rank fused + global head + shexp targets (as in Pi-Agent-v2, Pi-Hermes, multilingual-fix)
        const Adapter a = write_adapter(
            dir.path, "all-targets.gguf",
            {{"blk.39.attn_q.weight.lora_a", {2048, 2}, kF32},
             {"blk.39.attn_q.weight.lora_b", {2, 8192}, kF32},
             {"blk.38.attn_qkv_gate.weight.lora_a", {2048, 4}, kF32},
             {"blk.38.attn_qkv_gate.weight.lora_b", {4, 12288}, kF32},
             {"blk.38.ssm_beta_alpha.weight.lora_a", {2048, 4}, kF32},
             {"blk.38.ssm_beta_alpha.weight.lora_b", {4, 64}, kF32},
             {"blk.38.ffn_gate_shexp.weight.lora_a", {2048, 2}, kF32},
             {"blk.38.ffn_gate_shexp.weight.lora_b", {2, 512}, kF32},
             {"blk.38.ffn_up_shexp.weight.lora_a", {2048, 2}, kF32},
             {"blk.38.ffn_up_shexp.weight.lora_b", {2, 512}, kF32},
             {"blk.38.ffn_down_shexp.weight.lora_a", {512, 2}, kF32},
             {"blk.38.ffn_down_shexp.weight.lora_b", {2, 2048}, kF32},
             {"output.weight.lora_a", {2048, 2}, kF32},
             {"output.weight.lora_b", {2, 248320}, kF32}});
        check(load(a, g, err), "mixed-rank fused, shexp, and output.weight targets load together");
        const auto& ups = basalt::kernels::g_uploaded_items;
        const auto qkv = std::find_if(ups.begin(), ups.end(), [](const basalt::kernels::LoraItem& it) {
            return it.module == kLoraAttnQkvGate;
        });
        const auto head = std::find_if(ups.begin(), ups.end(), [](const basalt::kernels::LoraItem& it) {
            return it.module == kLoraOutput;
        });
        check(qkv != ups.end() && qkv->rank == 4 && qkv->scale == 4.0f,
              "fused attn_qkv_gate keeps its own alpha / rank scale (16 / 4)");
        check(head != ups.end() && head->layer == -1 && head->out == 248320,
              "output.weight uploads with layer -1 and vocab width");
        basalt::core::ModelGeometry gd = g;
        gd.n_expert = 0;
        check(!load(a, gd, err), "shexp targets are refused on a dense model");
    }
    {
        const Adapter a = write_adapter(dir.path, "arch.gguf", q_and_ssm(), "llama");
        check(!load(a, g, err) && err.find("not qwen4exp") != std::string::npos, "another architecture is refused");
    }
    {
        const Adapter a = write_adapter(dir.path, "kind.gguf", q_and_ssm(), "qwen4exp", "model");
        check(!load(a, g, err) && err.find("not an adapter") != std::string::npos, "a model GGUF is not an adapter");
    }
    {
        const Adapter a = write_adapter(dir.path, "target.gguf",
                                        {{"blk.38.unknown_proj.weight.lora_a", {2048, 2}, kF32}});
        check(!load(a, g, err) && err.find("unsupported LoRA target") != std::string::npos,
              "an unsupported target is refused");
    }
    {
        const Adapter a = write_adapter(dir.path, "layer.gguf",
                                        {{"blk.99.attn_q.weight.lora_a", {2048, 2}, kF32}});
        check(!load(a, g, err) && err.find("outside this model") != std::string::npos, "a layer past the model is refused");
    }
    {
        // the live pack's geometry is 40 layers (0..39): layer 40 is the boundary the runtime refuses
        const Adapter a = write_adapter(dir.path, "layer40.gguf",
                                        {{"blk.40.attn_q.weight.lora_a", {2048, 2}, kF32}});
        check(!load(a, g, err) && err.find("outside this model") != std::string::npos,
              "layer 40 is refused by the 40-layer model");
    }
    {
        const Adapter a = write_adapter(dir.path, "shape.gguf",
                                        {{"blk.39.attn_q.weight.lora_a", {2048, 2}, kF32},
                                         {"blk.39.attn_q.weight.lora_b", {2, 4096}, kF32}});
        check(!load(a, g, err) && err.find("on this model") != std::string::npos, "a wrong factor shape is refused");
    }
    {
        const Adapter a = write_adapter(dir.path, "pair.gguf",
                                        {{"blk.39.attn_q.weight.lora_a", {2048, 2}, kF32}});
        check(!load(a, g, err) && err.find("only lora_a") != std::string::npos, "an unpaired factor is refused");
    }
    {
        const Adapter a = write_adapter(dir.path, "rank.gguf",
                                        {{"blk.39.attn_q.weight.lora_a", {2048, 2}, kF32},
                                         {"blk.39.attn_q.weight.lora_b", {3, 8192}, kF32}});
        check(!load(a, g, err) && err.find("does not pair") != std::string::npos, "factors that disagree on the rank are refused");
    }
    {
        const Adapter a = write_adapter(dir.path, "gdn.gguf",
                                        {{"blk.38.attn_q.weight.lora_a", {2048, 2}, kF32},
                                         {"blk.38.attn_q.weight.lora_b", {2, 8192}, kF32}});
        check(!load(a, g, err) && err.find("GDN layer") != std::string::npos, "an attention factor on a GDN layer is refused");
    }
    {
        const Adapter a = write_adapter(dir.path, "qsa.gguf",
                                        {{"blk.39.ssm_out.weight.lora_a", {4096, 2}, kF32},
                                         {"blk.39.ssm_out.weight.lora_b", {2, 2048}, kF32}});
        check(!load(a, g, err) && err.find("full-attention layer") != std::string::npos,
              "an ssm_out factor on a full-attention layer is refused");
    }
    {
        const Adapter a = write_adapter(dir.path, "truncated.gguf",
                                        {{"blk.39.attn_q.weight.lora_a", {2048, 2}, kF32},
                                         {"blk.39.attn_q.weight.lora_b", {2, 8192}, kF32}}, "qwen4exp", "adapter", 8);
        check(!load(a, g, err) && err.find("truncated") != std::string::npos, "a truncated payload is refused before the read");
    }
    {
        const Adapter a = write_adapter(dir.path, "scale.gguf", q_and_ssm());
        check(!load(a, g, err, std::numeric_limits<float>::infinity()) && err.find("not finite") != std::string::npos,
              "a non-finite flag scale is refused");
    }
    {
        const Adapter a = write_adapter(dir.path, "value.gguf", q_and_ssm(), "qwen4exp", "adapter", 0,
                                        std::numeric_limits<float>::quiet_NaN());
        check(!load(a, g, err) && err.find("non-finite value") != std::string::npos,
              "a non-finite adapter value is refused");
    }
    {
        const Adapter a = write_adapter(dir.path, "upload.gguf", q_and_ssm());
        check(!load(a, g, err, 1.0f, false) && err.find("device upload refused") != std::string::npos,
              "a refused device upload fails the load instead of reporting success");
    }
    {
        // the real adapters are F16: known half values, so the loader's BF16 conversion is checked bit for bit
        const std::vector<uint16_t> halves = {0x3800, 0xB400, 0x3E00};   // 0.5, -0.25, 1.5
        const Adapter a = write_adapter(dir.path, "f16.gguf",
                                        {{"blk.39.attn_q.weight.lora_a", {2048, 2}, kF16},
                                         {"blk.39.attn_q.weight.lora_b", {2, 8192}, kF16, 2}},
                                        "qwen4exp", "adapter", 0, 0.0f, &halves);
        check(load(a, g, err), "an F16 adapter loads");
        const auto& ups = basalt::kernels::g_uploaded_items;
        const auto q = std::find_if(ups.begin(), ups.end(), [](const basalt::kernels::LoraItem& it) {
            return it.module == kLoraAttnQ;
        });
        check(q != ups.end() && q->a.size() == 4096 && q->b.size() == 16384,
              "F16 factors keep their rank x in and out x rank sizes");
        check(q != ups.end() && q->a[0] == basalt::kernels::bf16_from_f32(0.5f) &&
                  q->a[1] == basalt::kernels::bf16_from_f32(-0.25f) &&
                  q->a[2] == basalt::kernels::bf16_from_f32(1.5f),
              "F16 values convert to the expected BF16 bits");
        check(load(a, g, err, -1.0f) && basalt::kernels::g_uploaded_scale == -1.0f &&
                  basalt::kernels::g_uploaded_items[0].scale == 8.0f,
              "a negative --lora scale passes to upload alongside per-item alpha / rank");
        check(load(a, g, err, 0.0f) && basalt::kernels::g_uploaded_scale == 0.0f,
              "a zero --lora scale loads and is recorded as zero");
    }

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
