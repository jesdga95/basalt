#include "basalt/models/qwen4exp/loop.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace c = basalt::core;

namespace {
struct Tensor {
    std::vector<int64_t> shape;
    std::vector<float> values;
};
using Tensors = std::map<std::string, Tensor>;

const std::string metadata = R"({"version":3,"T_max":3,"loop_config":{
"mode":"gated_workspace","core_start":12,"core_end":28,"num_passes":3,
"max_passes":8,"max_trained_passes":3,"hc_count":4,"hidden_size":2048,
"entry_rank":1,"mixer_rank":1,"lora_alpha":32,"coda_lora_layers":0,
"per_pass_conditioning":true,"delta_rms_match":true,"loop_cd_omega":0,
"loop_cd_ref":"first","loop_cd_rms_match":true,"loop_cd_rms_mode":"per_stream",
"mixer_layers":[15,19,23,27],"mixer_source":"core_exit","s_hat_mode":"rms_match"}})";

Tensors tensors() {
    Tensors ts;
    auto add = [&](const std::string& name, std::vector<int64_t> shape, float value) {
        size_t n = 1;
        for (auto d : shape) n *= (size_t) d;
        ts.emplace(name, Tensor{std::move(shape), std::vector<float>(n, value)});
    };
    const std::string e = "workspace_entry.";
    add(e + "norm_s.weight", {8192}, 1.0f);
    add(e + "norm_a.weight", {8192}, 1.0f);
    add(e + "entry_a", {1, 16384}, 0.01f);
    add(e + "entry_b", {8192, 1}, 0.02f);
    for (const char* g : {"g_state", "g_mix"}) {
        add(e + g + "_base", {8192}, 0.1f);
        add(e + g + "_pass", {7, 8192}, 0.2f);
        add(e + g + "_rem", {7, 8192}, 0.3f);
    }
    for (int i : {3, 7, 11, 15}) {
        const std::string p = "core_steps." + std::to_string(i) + ".mixer.";
        add(p + "norm.weight", {8192}, 1.0f);
        add(p + "mix_a", {1, 8192}, 0.01f);
        add(p + "mix_b", {8192, 1}, 0.02f);
        for (const char* g : {"gamma", "delta_kappa"}) add(p + g, {8192}, 0.1f);
        for (const char* g : {"gamma_pass", "dkappa_pass"}) add(p + g, {7, 8192}, 0.2f);
        for (const char* g : {"gamma_rem", "dkappa_rem"}) add(p + g, {7, 8192}, 0.3f);
    }
    add("core_steps.0.layer.linear_attn.in_proj_qkv.lora_a", {16, 2048}, 0.01f);
    add("core_steps.0.layer.linear_attn.in_proj_qkv.lora_b", {8192, 16}, 0.0f);
    return ts;
}

std::string replace(std::string s, const std::string& from, const std::string& to) {
    const size_t p = s.find(from);
    if (p == std::string::npos) throw std::runtime_error("missing test metadata fragment");
    s.replace(p, from.size(), to);
    return s;
}

void write_fixture(const std::filesystem::path& path, const Tensors& ts, const std::string& js) {
    uint64_t offset = 0;
    std::string header = "{";
    for (const auto& [name, t] : ts) {
        if (header.size() != 1) header += ",";
        header += "\"" + name + "\":{\"dtype\":\"F32\",\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); ++i) header += (i ? "," : "") + std::to_string(t.shape[i]);
        const uint64_t end = offset + t.values.size() * sizeof(float);
        header += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(end) + "]}";
        offset = end;
    }
    header += "}";
    header.resize((header.size() + 7) & ~size_t(7), ' ');
    const uint64_t length = header.size();
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(&length), sizeof length);
    f.write(header.data(), (std::streamsize) header.size());
    for (const auto& [name, t] : ts)
        f.write(reinterpret_cast<const char*>(t.values.data()), (std::streamsize) (t.values.size() * sizeof(float)));
    if (!f) throw std::runtime_error("writing safetensors fixture failed");
    std::ofstream j(path.parent_path() / "adapter.json");
    j << js;
    if (!j) throw std::runtime_error("writing metadata fixture failed");
}

int failures = 0;
void check(bool ok, const char* name) {
    std::printf("  %-64s %s\n", name, ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}
float first(const float* device) {
    float value = 0;
    if (cudaMemcpy(&value, device, sizeof value, cudaMemcpyDeviceToHost) != cudaSuccess)
        throw std::runtime_error("reading uploaded table failed");
    return value;
}
}

int main(int argc, char** argv) {
    if (cudaFree(nullptr) != cudaSuccess) { std::printf("loop_loader: no CUDA device, skipped\n"); return 77; }
    const auto dir = std::filesystem::current_path() /
        (".loop-loader-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    if (!std::filesystem::create_directory(dir)) return 2;
    struct Cleanup {
        std::filesystem::path dir;
        ~Cleanup() { std::filesystem::remove_all(dir); }
    } cleanup{dir};
    const auto path = dir / "adapter.safetensors";
    c::ModelGeometry g;
    g.n_embd = 2048; g.n_layers = 40; g.ssm_v_heads = 32;
    g.ssm_value_dim = 4096; g.ssm_conv_channels = 8192; g.n_head = 16;
    g.n_expert = 256; g.n_ff = 512;
    std::string summary, err;
    const auto base = tensors();
    auto load = [&](const Tensors& ts, const std::string& js, int passes) {
        write_fixture(path, ts, js);
        return c::loop_adapter_load(path.string(), passes, g, summary, err);
    };
    auto refuses = [&](const Tensors& ts, const std::string& js, int passes, const char* name) {
        check(!load(ts, js, passes) && !err.empty(), name);
    };
    check(load(base, metadata, 1), "T=1 accepts v3 metadata without arch");
    check(!c::loop_config().on() && !c::loop_weights().arena && c::loop_weights().entry.empty() &&
          c::loop_weights().mixer.empty() && c::loop_weights().lora.empty(), "T=1 has no adapter device/state tables");
    const auto t1_hash = c::loop_config().fingerprint;
    check(load(base, metadata, 0) && c::loop_config().passes == 3, "default T resolves metadata.num_passes");
    check(c::loop_config().fingerprint != t1_hash, "effective passes participate in fingerprint");
    check(c::loop_config().mixer_layers == std::vector<int64_t>({15, 19, 23, 27}), "mixer indices are physical layers");
    bool sparse = true, zero = true;
    for (size_t i = 0; i < c::loop_weights().mixer.size(); ++i) {
        const auto& m = c::loop_weights().mixer[i];
        sparse &= (m.rank != 0) == (i % 16 % 4 == 3);
        if (m.rank) sparse &= m.n_embd == 2048;
    }
    for (const auto& set : c::loop_weights().lora) for (const auto& l : set) zero &= !l.on();
    check(sparse, "sparse full-index mixer tables and stream width");
    check(zero, "zero B pairs produce no enabled LoRA tables");
    check(first(c::loop_weights().entry[0].norm_s) == 1.0f, "v3 norm weights remain multiplicative");
    check(std::fabs(first(c::loop_weights().entry[0].gm) - std::tanh(0.6f)) < 1e-7f &&
          std::fabs(first(c::loop_weights().mixer[3].dk) - std::tanh(0.6f)) < 1e-7f,
          "entry mix and mixer kappa gates are tanh folded");
    check(load(base, metadata, 2) && c::loop_config().passes == 2, "explicit T=2");
    check(load(base, metadata, 3) && c::loop_config().passes == 3, "explicit T=3");
    refuses(base, metadata, 4, "refuse untrained/unsupported T=4");
    {
        const std::string four = replace(replace(metadata, "\"T_max\":3", "\"T_max\":4"), "\"max_trained_passes\":3",
                                         "\"max_trained_passes\":4");
        check(load(base, four, 4) && c::loop_config().passes == 4 && c::loop_weights().entry.size() == 3,
              "a checkpoint trained for 4 passes runs T=4");
        refuses(base, four, 5, "refuse T past max_trained_passes");
    }
    refuses(base, metadata, -1, "refuse negative passes");
    refuses(base, replace(metadata, "\"version\":3", "\"version\":1"), 1, "refuse legacy delta norm semantics");
    refuses(base, replace(metadata, "\"num_passes\":3", "\"num_passes\":0"), 0, "refuse invalid default passes");
    refuses(base, replace(metadata, "\"max_trained_passes\":3", "\"max_trained_passes\":2"), 3, "trained pass limit is authoritative");
    refuses(base, replace(metadata, "\"s_hat_mode\":\"rms_match\"", "\"s_hat_mode\":\"mul_ref_rms\""), 2, "refuse unsupported s_hat mode");
    refuses(base, replace(metadata, "\"loop_cd_omega\":0", "\"loop_cd_omega\":0.5"), 2, "refuse nonzero loop guidance");
    refuses(base, replace(metadata, "\"delta_rms_match\":true", "\"delta_rms_match\":false"), 2, "refuse legacy delta math");
    refuses(base, replace(metadata, "\"mixer_source\":\"core_exit\"", "\"mixer_source\":\"layer\""), 2, "refuse unsupported mixer source");
    refuses(base, replace(metadata, "\"hidden_size\":2048", "\"hidden_size\":2560"), 1, "T=1 validates HF geometry");
    refuses(base, replace(metadata, "\"core_start\":12", "\"core_start\":12.5"), 1, "refuse fractional core layer");
    refuses(base, replace(metadata, "\"delta_rms_match\":true,", ""), 1, "refuse missing required math config");
    {
        auto ts = base;
        ts.at("workspace_entry.norm_s.weight").shape = {4, 2048};
        refuses(ts, metadata, 1, "T=1 validates norm tensor shape");
        ts = base;
        ts.erase("core_steps.0.layer.linear_attn.in_proj_qkv.lora_a");
        refuses(ts, metadata, 1, "zero B still requires matching A");
        ts = base;
        ts.at("core_steps.0.layer.linear_attn.in_proj_qkv.lora_a").values[0] = std::numeric_limits<float>::quiet_NaN();
        refuses(ts, metadata, 1, "zero B still validates finite A");
        ts = base;
        ts.at("core_steps.0.layer.linear_attn.in_proj_qkv.lora_b").values[0] = std::numeric_limits<float>::infinity();
        refuses(ts, metadata, 1, "refuse nonfinite B");
        ts = base;
        ts.at("core_steps.0.layer.linear_attn.in_proj_qkv.lora_b").values[0] = 0.01f;
        for (int passes : {1, 2}) {
            refuses(ts, metadata, passes, "refuse nonzero B even for T=1");
            check(err.find("nonzero lora_b is unsupported") != std::string::npos, "nonzero B refusal explains unverified runtime");
        }
        ts = base;
        ts.emplace("core_steps.0.mixer.norm.weight", ts.at("core_steps.3.mixer.norm.weight"));
        refuses(ts, metadata, 1, "refuse unconfigured mixer tensor");
        ts = base;
        ts.at("workspace_entry.g_mix_rem").values.back() += 1.0f;
        check(load(ts, metadata, 1) && c::loop_config().fingerprint != t1_hash, "fingerprint covers unused conditioning rows");
        check(load(base, metadata + "\n", 1) && c::loop_config().fingerprint != t1_hash, "fingerprint covers exact JSON bytes");
    }
    if (argc > 1) {
        for (int passes : {1, 2, 3, 0}) {
            check(c::loop_adapter_load(argv[1], passes, g, summary, err), "released canonical fixture loads");
            std::printf("  %s%s\n", summary.c_str(), err.c_str());
        }
    }
    c::loop_configure({});
    return failures ? 1 : 0;
}
