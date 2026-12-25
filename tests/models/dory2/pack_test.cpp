// tests/models/dory2/pack_test.cpp - the dory2 pack reader against a tiny pack written here: the geometry, the tensor
// table with absolute offsets, and each refusal with its message. The pack has all three layer kinds (GDP, attention,
// MLP) and three conditioned layers.
#include "models/dory2/pack.hpp"


#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace basalt::models::dory2;
namespace core = basalt::core;

int g_failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what.c_str());
        ++g_failures;
    }
}

/// meta.geometry as key -> JSON text of the value.
using Geo = std::map<std::string, std::string>;

Geo tiny_geo() {
    return {
        {"hidden_size", "256"},
        {"vocab_size", "10"},
        {"intermediate_size", "24"},
        {"num_attention_heads", "4"},
        {"num_key_value_heads", "2"},
        {"head_dim", "128"},
        {"linear_num_key_heads", "2"},
        {"linear_key_head_dim", "16"},
        {"linear_num_value_heads", "4"},
        {"linear_value_head_dim", "16"},
        {"linear_num_householder", "2"},
        {"linear_conv_kernel_dim", "4"},
        {"n_input_layers", "1"},
        {"n_recurrent_layers", "2"},
        {"n_output_layers", "1"},
        {"loop_conditioning_hidden_size", "8"},
        {"loop_adapter_rank", "4"},
        {"loop_conditioning_max_loops", "4"},
        {"n_recurrent_loops", "4"},
        {"rms_norm_eps", "1e-5"},
        {"max_position_embeddings", "128"},
        {"num_hidden_layers", "4"},
        {"hidden_act", "\"relu2\""},
        {"tie_word_embeddings", "false"},
        {"loop_input_mixing", "true"},
        {"per_tensor_quantization", "null"},
        {"layer_types", "[\"linear_attention\",\"full_attention\",\"mlp\",\"linear_attention\"]"},
    };
}

/// The same geometry as a Geometry, for the tensor list the pack should carry.
Geometry tiny_geometry() {
    Geometry g;
    g.n_embd = 256, g.n_vocab = 10, g.n_ff = 24;
    g.n_head = 4, g.n_kv_head = 2, g.head_dim = 128;
    g.gdp_hk = 2, g.gdp_k = 16, g.gdp_hv = 4, g.gdp_v = 16, g.gdp_m = 2, g.conv = 4;
    g.n_in = 1, g.n_rec = 2, g.n_out = 1;
    g.cond_dim = 8, g.adapter_rank = 4, g.max_loops = 4, g.default_loops = 4;
    g.kinds = {Kind::Gdp, Kind::Attention, Kind::Mlp, Kind::Gdp};
    return g;
}

struct Tensor {
    std::string name;
    int type = 0;
    std::vector<uint64_t> shape;
    uint64_t bytes = 0, offset = 0;
};

/// The tensor table the geometry implies, packed back to back in a gguf section of `gguf_bytes`.
std::vector<Tensor> tensors_for(const Geometry& g, uint64_t& gguf_bytes) {
    std::vector<Tensor> out;
    uint64_t off = 0;
    for (const TensorSpec& s : expected_tensors(g)) {
        Tensor t;
        t.name = s.name;
        t.type = s.matrix ? kTypeBf16 : kTypeF32;
        t.shape = s.shape;
        uint64_t n = 1;
        for (uint64_t d : s.shape) n *= d;
        t.bytes = n * (s.matrix ? 2 : 4);
        t.offset = off;
        off += t.bytes;
        out.push_back(t);
    }
    gguf_bytes = off;
    return out;
}

Tensor& at(std::vector<Tensor>& ts, const std::string& name) {
    for (Tensor& t : ts)
        if (t.name == name) return t;
    std::abort();
}

/// Writes a .basalt file: header, the meta section (JSON) at 2 MiB, the gguf section (zeros) at the next 2 MiB.
bool write_pack(const std::string& path, const std::string& arch, const Geo& geo, const std::vector<Tensor>& ts,
                uint64_t gguf_bytes) {
    std::string json = "{\"arch\":\"" + arch + "\",\"geometry\":{";
    bool first = true;
    for (const auto& [k, v] : geo) {
        json += std::string(first ? "" : ",") + "\"" + k + "\":" + v;
        first = false;
    }
    json += "},\"tensors\":{";
    first = true;
    for (const Tensor& t : ts) {
        json += std::string(first ? "" : ",") + "\"" + t.name + "\":{\"type_id\":" + std::to_string(t.type) +
                ",\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); ++i) json += (i ? "," : "") + std::to_string(t.shape[i]);
        json += "],\"bytes\":" + std::to_string(t.bytes) + ",\"offset\":" + std::to_string(t.offset) + "}";
        first = false;
    }
    json += "}}";

    const uint64_t align = core::kSectionAlign;
    const uint64_t meta_off = align;
    const uint64_t gguf_off = meta_off + align * ((json.size() + align - 1) / align);
    std::vector<uint8_t> file(gguf_off + gguf_bytes, 0);

    core::FileHeader h{};
    std::memcpy(h.magic, core::kModelMagic, sizeof h.magic);
    h.version = core::kModelVersion;
    h.n_sections = 2;
    h.file_bytes = file.size();
    core::SectionEntry e[2]{};
    std::strcpy(e[0].name, "meta");
    e[0].offset = meta_off;
    e[0].bytes = json.size();
    std::strcpy(e[1].name, "gguf");
    e[1].offset = gguf_off;
    e[1].bytes = gguf_bytes;
    std::memcpy(file.data(), &h, sizeof h);
    std::memcpy(file.data() + sizeof h, e, sizeof e);
    std::memcpy(file.data() + meta_off, json.data(), json.size());

    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const bool ok = std::fwrite(file.data(), 1, file.size(), f) == file.size();
    return std::fclose(f) == 0 && ok;
}

/// Opens `path` and expects a refusal whose message contains `want`.
void expect_refused(const char* what, const std::string& path, const std::string& want) {
    Pack p;
    std::string err;
    if (open_pack(path, p, err)) {
        check(false, std::string(what) + ": the pack opened");
        return;
    }
    check(err.find(want) != std::string::npos, std::string(what) + ": message '" + err + "' lacks '" + want + "'");
}

}  // namespace

int main() {
    const std::string path =
        (std::filesystem::temp_directory_path() / ("dory2_pack_test_" + std::to_string(std::random_device{}()))).string();

    uint64_t gguf_bytes = 0;
    const std::vector<Tensor> good = tensors_for(tiny_geometry(), gguf_bytes);
    const uint64_t gguf_off = 4ull << 20;   // the meta section takes one 2 MiB slot
    check(write_pack(path, "dory2", tiny_geo(), good, gguf_bytes), "the fixture is written");

    Pack p;
    std::string err;
    const bool ok = open_pack(path, p, err);
    check(ok, "a valid pack opens" + (ok ? std::string() : ": " + err));
    if (ok) {
        const Geometry& g = p.geo;
        check(g.n_embd == 256 && g.n_vocab == 10 && g.n_ff == 24, "embedding, vocabulary and MLP widths");
        check(g.n_head == 4 && g.n_kv_head == 2 && g.head_dim == 128, "attention heads");
        check(g.gdp_hk == 2 && g.gdp_k == 16 && g.gdp_hv == 4 && g.gdp_v == 16 && g.gdp_m == 2 && g.conv == 4,
              "GDP geometry");
        check(g.n_in == 1 && g.n_rec == 2 && g.n_out == 1, "the three blocks");
        check(g.cond_dim == 8 && g.adapter_rank == 4 && g.max_loops == 4 && g.default_loops == 4, "loop geometry");
        check(g.context == 128 && g.eps > 9.9e-6f && g.eps < 1.01e-5f, "context and eps");
        check(g.hidden_act == "relu2" && !g.tie_word_embeddings && g.input_mixing && !g.per_tensor_quantization,
              "the model's flags");
        check(g.n_layers() == 4 && g.n_cond() == 3, "four physical layers, three conditioned");
        check(g.kinds == std::vector<Kind>({Kind::Gdp, Kind::Attention, Kind::Mlp, Kind::Gdp}), "layer kinds");

        const TensorRef* emb = p.find("token_embd.weight");
        check(emb && emb->offset == gguf_off && emb->bytes == 256 * 10 * 2, "token_embd at the gguf section's start");
        check(emb && emb->shape == std::vector<uint64_t>({256, 10}) && emb->type == kTypeBf16, "token_embd shape and type");
        const TensorRef* out = p.find("output.weight");
        check(out && out->offset == gguf_off + 5120, "output.weight follows token_embd");
        const TensorRef* last = p.find("state_alpha");
        check(last && last->offset == gguf_off + gguf_bytes - 1024 && last->type == kTypeF32, "state_alpha is last");
        const TensorRef* q = p.find("blk.1.attn_q.weight");
        check(q && q->shape == std::vector<uint64_t>({256, 512}), "attention q is [D, H*hd]");
        const TensorRef* up = p.find("blk.2.ffn_up.weight");
        check(up && up->shape == std::vector<uint64_t>({256, 24}), "MLP up is [D, F]");
        check(p.find("blk.0.gdp_q.weight") != nullptr, "layer 0 is a GDP layer");
        check(p.find("blk.0.cond_gamma.weight") == nullptr && p.find("blk.1.cond_gamma.weight") != nullptr,
              "only layers n_in.. are conditioned");
        check(p.find("blk.0.attn_q.weight") == nullptr, "the GDP layer has no attention");
    }

    // Refusals. Each case rewrites the good pack's meta or table.
    {
        Geo geo = tiny_geo();
        write_pack(path, "glm5next", geo, good, gguf_bytes);
        expect_refused("wrong arch", path, "not a dory2 pack");
    }
    {
        Geo geo = tiny_geo();
        geo.erase("hidden_size");
        write_pack(path, "dory2", geo, good, gguf_bytes);
        expect_refused("missing geometry key", path, "meta.geometry lacks hidden_size");
    }
    {
        Geo geo = tiny_geo();
        geo["hidden_act"] = "\"gelu\"";
        write_pack(path, "dory2", geo, good, gguf_bytes);
        expect_refused("hidden_act", path, "hidden_act is 'gelu'");
    }
    {
        Geo geo = tiny_geo();
        geo["tie_word_embeddings"] = "true";
        write_pack(path, "dory2", geo, good, gguf_bytes);
        expect_refused("tied head", path, "tie_word_embeddings");
    }
    {
        Geo geo = tiny_geo();
        geo["loop_input_mixing"] = "false";
        write_pack(path, "dory2", geo, good, gguf_bytes);
        expect_refused("loop_input_mixing false", path, "loop_input_mixing is off");
    }
    {
        Geo geo = tiny_geo();
        geo["num_hidden_layers"] = "5";
        write_pack(path, "dory2", geo, good, gguf_bytes);
        expect_refused("layer count mismatch", path, "layer_types has 4 entries, num_hidden_layers is 5");
    }
    {
        Geo geo = tiny_geo();
        geo["num_key_value_heads"] = "3";
        write_pack(path, "dory2", geo, good, gguf_bytes);
        expect_refused("heads not divisible", path, "head_count is not a multiple of head_count_kv");
    }
    for (const auto& [key, value, want] : {std::array<const char*, 3>{"head_dim", "64", "head_dim is 64"},
                                           {"hidden_size", "384", "hidden_size must be a multiple of 256"},
                                           {"num_attention_heads", "34", "more than 16 attention heads"},
                                           {"intermediate_size", "25", "widths must be even"},
                                           {"linear_key_head_dim", "48", "linear_key_head_dim is 48"},
                                           {"linear_value_head_dim", "20", "linear_value_head_dim is 20"},
                                           {"linear_num_householder", "5", "linear_num_householder is 5"},
                                           {"max_position_embeddings", "0", "max_position_embeddings must be positive"},
                                           {"vocab_size", "2000000", "vocab_size is 2000000, the limit is"},
                                           {"linear_num_value_heads", "65504", "GDP value width is"},
                                           {"n_input_layers", "2147483647", "n_input_layers is 2147483647"},
                                           {"n_output_layers", "1e30", "lacks n_output_layers in the range of an int"}}) {
        Geo geo = tiny_geo();
        geo[key] = value;
        write_pack(path, "dory2", geo, good, gguf_bytes);
        expect_refused(std::string("a shape the kernels do not take: ").append(key).c_str(), path, want);
    }
    {
        // A mixed pack: one matrix of each packed format, the NVFP4 one with its scale.
        std::vector<Tensor> ts = good;
        Tensor& nv = at(ts, "output.weight");
        nv.type = kTypeNvfp4, nv.bytes = 256 / 64 * 36 * 10;
        Tensor& mx = at(ts, "state_update.weight");
        mx.type = kTypeMxfp8, mx.bytes = 256 / 128 * 132 * 256;
        write_pack(path, "dory2", tiny_geo(), ts, gguf_bytes);
        expect_refused("packed matrix without the flag", path, "tensor output.weight is not BF16");
        Geo geo = tiny_geo();
        geo["per_tensor_quantization"] = "true";
        write_pack(path, "dory2", geo, ts, gguf_bytes);
        expect_refused("missing matrix scale", path, "missing tensor output.scale");
        ts.push_back(Tensor{"output.scale", kTypeF32, {1}, 4, 0});
        write_pack(path, "dory2", geo, ts, gguf_bytes);
        {
            Pack p;
            std::string err;
            check(open_pack(path, p, err), "a mixed pack opens: " + err);
            const TensorRef *a = p.find("output.weight"), *b = p.find("state_update.weight");
            check(a && a->type == kTypeNvfp4 && b && b->type == kTypeMxfp8 && p.find("output.scale"), "the mixed types are kept");
        }
        std::vector<Tensor> wrong = ts;
        at(wrong, "state_update.weight").bytes += 132;
        write_pack(path, "dory2", geo, wrong, gguf_bytes);
        expect_refused("packed byte count", path, "tensor state_update.weight has the wrong byte count");
        wrong = ts;
        at(wrong, "token_embd.weight").type = kTypeMxfp8;
        write_pack(path, "dory2", geo, wrong, gguf_bytes);
        expect_refused("packed embedding", path, "tensor token_embd.weight is not BF16");
        wrong = ts;
        wrong.push_back(Tensor{"state_update.scale", kTypeF32, {1}, 4, 0});
        write_pack(path, "dory2", geo, wrong, gguf_bytes);
        expect_refused("a scale no matrix needs", path, "unknown tensor state_update.scale");
    }
    {
        std::vector<Tensor> ts = good;
        ts.erase(std::find_if(ts.begin(), ts.end(), [](const Tensor& t) { return t.name == "blk.1.attn_q.weight"; }));
        write_pack(path, "dory2", tiny_geo(), ts, gguf_bytes);
        expect_refused("missing tensor", path, "missing tensor blk.1.attn_q.weight");
    }
    {
        std::vector<Tensor> ts = good;
        ts.push_back(Tensor{"blk.9.junk", 0, {1}, 4, 0});
        write_pack(path, "dory2", tiny_geo(), ts, gguf_bytes);
        expect_refused("unknown tensor", path, "unknown tensor blk.9.junk");
    }
    {
        std::vector<Tensor> ts = good;
        at(ts, "output.weight").type = kTypeF32;
        write_pack(path, "dory2", tiny_geo(), ts, gguf_bytes);
        expect_refused("wrong type", path, "tensor output.weight is not BF16");
    }
    {
        std::vector<Tensor> ts = good;
        at(ts, "output_norm.weight").shape = {257};
        write_pack(path, "dory2", tiny_geo(), ts, gguf_bytes);
        expect_refused("wrong shape", path, "tensor output_norm.weight has the wrong shape");
    }
    {
        std::vector<Tensor> ts = good;
        at(ts, "state_alpha").offset = gguf_bytes - 60;
        write_pack(path, "dory2", tiny_geo(), ts, gguf_bytes);
        expect_refused("offset outside the section", path, "tensor state_alpha lies outside the gguf section");
    }

    std::remove(path.c_str());
    if (g_failures == 0) std::printf("dory2 pack_test: all checks passed\n");
    return g_failures == 0 ? 0 : 1;
}
