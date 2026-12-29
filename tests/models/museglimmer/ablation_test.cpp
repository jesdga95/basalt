// tests/models/museglimmer/ablation_test.cpp - OpenUncensored abliteration_edit.safetensors loader and validator (CPU).
#include "models/museglimmer/ablation.hpp"
#include "models/museglimmer/adapter.hpp"
#include "basalt/program/options.hpp"

#include "basalt/platform/file.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace mg = basalt::models::museglimmer;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

struct TensorSpec {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

std::vector<uint8_t> f32_bytes(const std::vector<float>& v) {
    std::vector<uint8_t> out(v.size() * sizeof(float));
    if (!out.empty()) std::memcpy(out.data(), v.data(), out.size());
    return out;
}

bool write_safetensors(const std::string& path, const std::vector<TensorSpec>& tensors, const std::string& recipe = "") {
    std::ostringstream hdr;
    hdr << "{";
    bool first = true;
    if (!recipe.empty()) {
        hdr << "\"__metadata__\":{\"recipe\":\"" << recipe << "\"}";
        first = false;
    }
    uint64_t off = 0;
    std::vector<uint8_t> payload;
    for (const TensorSpec& t : tensors) {
        if (!first) hdr << ",";
        first = false;
        const uint64_t begin = off;
        off += (uint64_t) t.bytes.size();
        hdr << "\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); ++i) {
            if (i) hdr << ",";
            hdr << t.shape[i];
        }
        hdr << "],\"data_offsets\":[" << begin << "," << off << "]}";
        payload.insert(payload.end(), t.bytes.begin(), t.bytes.end());
    }
    hdr << "}";
    const std::string h = hdr.str();
    const uint64_t hlen = (uint64_t) h.size();
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(h.data(), (std::streamsize) h.size());
    if (!payload.empty()) f.write(reinterpret_cast<const char*>(payload.data()), (std::streamsize) payload.size());
    return (bool) f;
}

struct TempDir {
    std::filesystem::path dir;
    TempDir() {
        dir = std::filesystem::path(basalt::platform::temp_dir()) / "basalt_mg_ablation_test";
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    std::string path(const std::string& name) const { return (dir / name).string(); }
};

}  // namespace

int main() {
    TempDir tmp;
    mg::AblationBank bank;
    std::string err;

    // 1. Valid multi-layer file: [E, 1] and [E] vector shapes, [1] and [] strengths,
    //    auxiliary tensors ignored, zero-strength sublayer skipped, non-unit vector normalized.
    {
        const std::string p = tmp.path("valid.safetensors");
        const std::vector<TensorSpec> ts = {
            {"V.layers.0.attn.V", "F32", {4, 1}, f32_bytes({3.0f, 4.0f, 0.0f, 0.0f})},   // norm 5 -> {0.6, 0.8, 0, 0}
            {"V.layers.0.attn.s", "F32", {1}, f32_bytes({1.0f})},
            {"V.layers.0.mlp.V", "F32", {4}, f32_bytes({0.0f, 0.0f, 2.0f, 0.0f})},
            {"V.layers.0.mlp.s", "F32", {}, f32_bytes({0.5f})},
            {"V.layers.1.attn.V", "F32", {4, 1}, f32_bytes({1.0f, 0.0f, 0.0f, 0.0f})},
            {"V.layers.1.attn.s", "F32", {1}, f32_bytes({0.0f})},                        // inactive (s == 0)
            {"direction", "F32", {4}, f32_bytes({1.0f, 1.0f, 1.0f, 1.0f})},              // auxiliary, ignored
            {"layers.0.B", "F32", {4, 1}, f32_bytes({1.0f, 0.0f, 0.0f, 0.0f})},          // auxiliary, ignored
        };
        check(write_safetensors(p, ts, "rmean28_s1.0"), "write valid safetensors");
        const bool ok = mg::load_ablation_file(p, 2, 4, bank, err);
        check(ok, "valid safetensors loads");
        check(bank.recipe == "rmean28_s1.0", "recipe metadata read");
        check(bank.attn_active == 1 && bank.mlp_active == 1, "active counts exclude s==0 and absent layers");
        check(bank.layers.size() == 2, "bank has one entry per layer");
        check(bank.layers[0].attn.size() == 4 && std::fabs(bank.layers[0].attn[0] - 0.6f) < 1e-6f &&
                  std::fabs(bank.layers[0].attn[1] - 0.8f) < 1e-6f && bank.layers[0].attn_scale == 1.0f,
              "layer 0 attn normalized to unit vector");
        check(bank.layers[0].mlp.size() == 4 && std::fabs(bank.layers[0].mlp[2] - 1.0f) < 1e-6f &&
                  bank.layers[0].mlp_scale == 0.5f,
              "layer 0 mlp supports 1D [E] and scalar [] strength");
        check(bank.layers[1].attn.empty() && bank.layers[1].mlp.empty(), "s==0 and omitted sublayers remain inactive");
    }

    // 2. Missing file and directory path rejected
    check(!mg::load_ablation_file(tmp.path("does_not_exist.safetensors"), 2, 4, bank, err), "missing file rejected");
    check(!mg::load_ablation_file(tmp.dir.string(), 2, 4, bank, err), "directory path rejected");

    // 3. Truncated / bad header rejected
    {
        const std::string p = tmp.path("tiny.safetensors");
        std::ofstream f(p, std::ios::binary);
        f.write("1234", 4);
        f.close();
        check(!mg::load_ablation_file(p, 2, 4, bank, err), "truncated file rejected");
    }
    {
        const std::string p = tmp.path("bad_hdr.safetensors");
        std::ofstream f(p, std::ios::binary);
        const uint64_t huge = 99999;
        f.write(reinterpret_cast<const char*>(&huge), 8);
        f.write("{}", 2);
        f.close();
        check(!mg::load_ablation_file(p, 2, 4, bank, err), "out-of-range header length rejected");
    }

    // 4. Missing matching .s rejected
    {
        const std::string p = tmp.path("missing_s.safetensors");
        check(write_safetensors(p, {{"V.layers.0.attn.V", "F32", {4, 1}, f32_bytes({1.f, 0.f, 0.f, 0.f})}}), "write missing_s");
        check(!mg::load_ablation_file(p, 2, 4, bank, err), "missing matching .s rejected");
    }

    // 5. Layer index out of range rejected
    {
        const std::string p = tmp.path("bad_layer.safetensors");
        check(write_safetensors(p, {
                                       {"V.layers.2.attn.V", "F32", {4, 1}, f32_bytes({1.f, 0.f, 0.f, 0.f})},
                                       {"V.layers.2.attn.s", "F32", {1}, f32_bytes({1.f})},
                                   }),
              "write bad_layer");
        check(!mg::load_ablation_file(p, 2, 4, bank, err), "out-of-range layer rejected");
    }

    // 6. Wrong dtype rejected
    {
        const std::string p = tmp.path("bad_dtype.safetensors");
        check(write_safetensors(p, {
                                       {"V.layers.0.attn.V", "BF16", {4, 1}, std::vector<uint8_t>(8, 0)},
                                       {"V.layers.0.attn.s", "F32", {1}, f32_bytes({1.f})},
                                   }),
              "write bad_dtype");
        check(!mg::load_ablation_file(p, 2, 4, bank, err), "non-F32 dtype rejected");
    }

    // 7. Wrong shape rejected ([E, 2])
    {
        const std::string p = tmp.path("bad_shape.safetensors");
        check(write_safetensors(p, {
                                       {"V.layers.0.attn.V", "F32", {4, 2}, f32_bytes({1, 0, 0, 0, 0, 1, 0, 0})},
                                       {"V.layers.0.attn.s", "F32", {1}, f32_bytes({1.f})},
                                   }),
              "write bad_shape");
        check(!mg::load_ablation_file(p, 2, 4, bank, err), "rank-2 shape [E, 2] rejected");
    }

    // 8. Non-finite values rejected
    {
        const std::string p = tmp.path("nan.safetensors");
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        check(write_safetensors(p, {
                                       {"V.layers.0.attn.V", "F32", {4, 1}, f32_bytes({qnan, 0.f, 0.f, 0.f})},
                                       {"V.layers.0.attn.s", "F32", {1}, f32_bytes({1.f})},
                                   }),
              "write nan");
        check(!mg::load_ablation_file(p, 2, 4, bank, err), "NaN direction rejected");
    }

    // 9. Zero-norm vector with non-zero strength rejected
    {
        const std::string p = tmp.path("zero_v.safetensors");
        check(write_safetensors(p, {
                                       {"V.layers.0.attn.V", "F32", {4, 1}, f32_bytes({0.f, 0.f, 0.f, 0.f})},
                                       {"V.layers.0.attn.s", "F32", {1}, f32_bytes({1.f})},
                                   }),
              "write zero_v");
        check(!mg::load_ablation_file(p, 2, 4, bank, err), "zero-norm vector with s!=0 rejected");
    }

    // 10. File with no active V.layers.* entries rejected
    {
        const std::string p = tmp.path("unrelated.safetensors");
        check(write_safetensors(p, {{"some.other.weight", "F32", {4}, f32_bytes({1.f, 2.f, 3.f, 4.f})}}), "write unrelated");
        check(!mg::load_ablation_file(p, 2, 4, bank, err), "unrelated safetensors without V.layers.* rejected");
    }

    // 10b. Non-canonical zero-padded layer name rejected
    {
        const std::string p = tmp.path("zero_pad.safetensors");
        check(write_safetensors(p, {
                                       {"V.layers.0.attn.V", "F32", {4, 1}, f32_bytes({1.f, 0.f, 0.f, 0.f})},
                                       {"V.layers.0.attn.s", "F32", {1}, f32_bytes({1.f})},
                                       {"V.layers.01.mlp.V", "F32", {4, 1}, f32_bytes({0.f, 1.f, 0.f, 0.f})},
                                       {"V.layers.01.mlp.s", "F32", {1}, f32_bytes({1.f})},
                                   }),
              "write zero_pad");
        check(!mg::load_ablation_file(p, 2, 4, bank, err), "zero-padded layer index rejected");
    }

    // 11. Adapter finish_flags validation for --ablate
    {
        auto adapter = mg::make_adapter();
        basalt::program::CommonOptions o;
        o.ablate_file = tmp.path("valid.safetensors");
        check(!adapter->finish_flags(o).has_value(), "adapter accepts existing regular --ablate file");
        o.ablate_file = tmp.path("does_not_exist.safetensors");
        check(adapter->finish_flags(o).has_value(), "adapter refuses missing --ablate file");
        o.ablate_file = tmp.dir.string();
        check(adapter->finish_flags(o).has_value(), "adapter refuses directory --ablate path");
    }

    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
