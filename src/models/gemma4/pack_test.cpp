// src/models/gemma4/pack_test.cpp - CPU unit tests for the Gemma 4 pack's key sharing and per-layer embeddings (E4B):
// open_pack's geometry and refusals, the drafter's source layers and the caches' bytes (cache_plan.hpp). No GPU.
#include "models/gemma4/cache_plan.hpp"
#include "models/gemma4/pack.hpp"

#include "basalt/core/model_format.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

using namespace basalt::models::gemma4;

namespace {

int g_fail = 0;

void check(bool ok, const char* what, const std::string& detail = {}) {
    if (ok) return;
    if (detail.empty()) std::printf("FAIL: %s\n", what);
    else std::printf("FAIL: %s (%s)\n", what, detail.c_str());
    ++g_fail;
}

using SectionSpec = std::pair<std::string, std::vector<uint8_t>>;

bool write_pack(const std::filesystem::path& path, const std::vector<SectionSpec>& secs) {
    using namespace basalt::core;
    std::vector<uint8_t> head((size_t) kHeaderBytes, 0);
    FileHeader h{};
    std::memcpy(h.magic, kModelMagic, sizeof kModelMagic);
    h.version = kModelVersion;
    h.n_sections = (uint32_t) secs.size();
    uint64_t off = kSectionAlign;
    std::vector<uint64_t> offs;
    for (size_t i = 0; i < secs.size(); ++i) {
        SectionEntry e{};
        std::memcpy(e.name, secs[i].first.data(), std::min(secs[i].first.size(), sizeof e.name));
        e.offset = off;
        e.bytes = secs[i].second.size();
        std::memcpy(head.data() + sizeof(FileHeader) + i * sizeof(SectionEntry), &e, sizeof e);
        offs.push_back(off);
        off = ((off + e.bytes + kSectionAlign - 1) / kSectionAlign) * kSectionAlign;
        if (off == offs.back()) off += kSectionAlign;
    }
    h.file_bytes = off;
    std::memcpy(head.data(), &h, sizeof h);
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(head.data()), (std::streamsize) head.size());
    for (size_t i = 0; i < secs.size(); ++i) {
        if (secs[i].second.empty()) continue;
        f.seekp((std::streamoff) offs[i]);
        f.write(reinterpret_cast<const char*>(secs[i].second.data()), (std::streamsize) secs[i].second.size());
    }
    const char zero = 0;
    f.seekp((std::streamoff) (h.file_bytes - 1));
    f.write(&zero, 1);
    return (bool) f;
}

// A Gemma 4 E4B text geometry (42 layers, every sixth full, 18 sharing their keys): its gguf_kv with the optional keys
// as given (empty: left out).
struct Spec {
    int n_layers = 42;
    std::string kv_source;   // JSON array, or empty
    std::string ple_length = "256", ple_scale = "16.0";

    bool full(int l) const { return l % 6 == 5; }
    std::string meta() const {
        std::string pattern = "[";
        for (int l = 0; l < n_layers; ++l) pattern += std::string(l ? "," : "") + (full(l) ? "false" : "true");
        pattern += "]";
        std::string kv = R"({"gemma4.block_count":)" + std::to_string(n_layers) +
                         R"(,"gemma4.embedding_length":2560,"gemma4.feed_forward_length":10240,)"
                         R"("gemma4.attention.head_count":8,"gemma4.attention.head_count_kv":2,"gemma4.attention.head_count_kv_full":2,)"
                         R"("gemma4.attention.key_length":256,"gemma4.attention.key_length_full":512,"gemma4.attention.sliding_window":512,)"
                         R"("gemma4.attention.k_eq_v":false,"gemma4.attention.sliding_window_pattern":)" + pattern +
                         R"(,"gemma4.attention.layer_norm_rms_epsilon":1e-6,"gemma4.rope.freq_base":1000000.0,)"
                         R"("gemma4.rope.freq_base_swa":10000.0,"gemma4.rope.partial_rotary_factor":0.25,)"
                         R"("gemma4.final_logit_softcapping":30.0,"gemma4.embedding_scale":50.5,"gemma4.image_token_id":3,)"
                         R"("gemma4.context_length":131072,"tokenizer.ggml.tokens":["a","b","c","d"])";
        if (!kv_source.empty()) kv += R"(,"gemma4.attention.kv_source":)" + kv_source;
        if (!ple_length.empty()) kv += R"(,"gemma4.per_layer_input_length":)" + ple_length;
        if (!ple_scale.empty()) kv += R"(,"gemma4.per_layer_embedding_scale":)" + ple_scale;
        return R"({"arch":"gemma4","gguf_kv":)" + kv + R"(},"tensors":{}})";
    }
};

// E4B's sources: layers 24.. read layer 22 (window) or 23 (full)
std::string e4b_sources(const Spec& s) {
    std::string a = "[";
    for (int l = 0; l < s.n_layers; ++l) a += (l ? "," : "") + std::to_string(l < 24 ? l : s.full(l) ? 23 : 22);
    return a + "]";
}

int g_case = 0;

bool open(const Spec& s, Pack& p, std::string& err) {
    const std::filesystem::path path = std::filesystem::temp_directory_path() / ("gemma4_pack_test_" + std::to_string(++g_case) + ".basalt");
    const std::string m = s.meta();
    bool ok = write_pack(path, {{"meta", std::vector<uint8_t>(m.begin(), m.end())}, {"gguf", std::vector<uint8_t>(256, 0)}});
    if (!ok) err = "write_pack failed";
    else {
        const std::u8string u = path.u8string();   // open_pack takes UTF-8
        ok = open_pack(std::string(reinterpret_cast<const char*>(u.data()), u.size()), p, err);
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
    return ok;
}

void expect_reject(const Spec& s, const char* label, const char* needle) {
    Pack p;
    std::string err;
    const bool ok = open(s, p, err);
    check(!ok && err.find(needle) != std::string::npos, label, ok ? "accepted" : err);
}

}  // namespace

int main() {
    Spec e4b;
    e4b.kv_source = e4b_sources(e4b);
    {   // E4B: the owners, the drafter's sources and the per-layer embeddings
        Pack p;
        std::string err;
        check(open(e4b, p, err), "E4B pack opens", err);
        const Geometry& g = p.geo;
        check(g.kv_src.size() == 42, "E4B kv_source length");
        check(g.owns_kv(0) && g.owns_kv(22) && g.owns_kv(23), "E4B owners keep their caches");
        check(!g.owns_kv(24) && g.kv_owner(24) == 22 && g.kv_owner(29) == 23 && g.kv_owner(41) == 23, "E4B sharing layers");
        check(g.drafter_source(true) == 22 && g.drafter_source(false) == 23, "E4B drafter sources are the owners");
        check(g.kv_layers() == 24, "E4B prompt chunks stop after the last owner");
        check(g.n_ple == 256 && g.ple_scale == 16.f, "E4B per-layer embeddings");
        // 24 owners: 20 window layers (2 heads of 256, K and V, fp16: 2048 bytes a position over 512 + kChunk), 4 full
        // (2 heads of 512: 4096 bytes a position over the context)
        const uint64_t ring = 2048ull * (512 + kChunk), cells = 4096ull * 8192;
        check(layer_cache_bytes(g, 24, 8192, KvType::F16) == 0, "a sharing layer has no caches");
        check(caches_bytes(g, 8192, KvType::F16) == 20 * ring + 4 * cells, "E4B caches' bytes",
              std::to_string(caches_bytes(g, 8192, KvType::F16)));
        check(full_position_bytes(g, KvType::F16) == 4 * 4096 && full_position_bytes(g, KvType::F8) == 4 * 2048,
              "E4B full layers' bytes a position");
        std::vector<uint64_t> full, rings;
        int64_t cap = 0;
        check(pool_cells(g, KvType::F16, full, rings, cap) && full.size() == 8 && rings.size() == 40 && cap == 512 + kChunk,
              "E4B pool cells");
    }
    {   // a pack with neither key (the 31B's): every layer its own, no per-layer embeddings
        Spec s;
        s.ple_length.clear(), s.ple_scale.clear();
        Pack p;
        std::string err;
        check(open(s, p, err), "unshared pack opens", err);
        const Geometry& g = p.geo;
        check(g.kv_src.empty() && g.owns_kv(41) && g.kv_owner(30) == 30 && g.n_ple == 0, "unshared geometry");
        check(g.kv_layers() == 42, "unshared prompt chunks run every layer");
        check(g.drafter_source(true) == 40 && g.drafter_source(false) == 41, "unshared drafter sources are the last layers");
        check(caches_bytes(g, 8192, KvType::F16) == 35 * 2048ull * (512 + kChunk) + 7 * 4096ull * 8192, "unshared caches' bytes");
        check(full_position_bytes(g, KvType::F16) == 7 * 4096, "unshared full layers' bytes a position");
    }
    {   // the refusals
        Spec s = e4b;
        s.kv_source = "[0,1,2]";
        expect_reject(s, "kv_source of another length", "key sharing");
        std::string a = "[1";
        for (int l = 1; l < 42; ++l) a += "," + std::to_string(l);
        s.kv_source = a + "]";
        expect_reject(s, "a layer reads a later layer", "key sharing");
        a = "[";
        for (int l = 0; l < 42; ++l) a += (l ? "," : "") + std::to_string(l == 24 ? 23 : l);
        s.kv_source = a + "]";
        expect_reject(s, "a window layer reads a full layer", "key sharing");
        a = "[";
        for (int l = 0; l < 42; ++l) a += (l ? "," : "") + std::to_string(l == 25 ? 24 : l == 24 ? 22 : l);
        s.kv_source = a + "]";
        expect_reject(s, "a layer reads a layer that shares", "key sharing");
        s = e4b;
        s.ple_length = "200";
        expect_reject(s, "per-layer width not of 128s", "per-layer embedding");
        s = e4b;
        s.ple_scale = "0";
        expect_reject(s, "per-layer scale of 0", "per-layer embedding");
        s = e4b;
        s.ple_scale.clear();
        expect_reject(s, "per-layer width without its scale", "per_layer_embedding_scale");
    }
    if (g_fail) {
        std::printf("%d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("gemma4_pack_test: ok\n");
    return 0;
}
