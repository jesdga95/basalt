// tests/artifact/glp_test.cpp - the GLP reader (basalt/artifact/glp.hpp) on synthetic files (no model, no GPU): a file
// as the spec writes it is taken with its alpha, a plain control vector passes untouched, and every rule a reader
// must hold refuses the file: version, mode (and absent mode = add), hook point, rank, layer 0, names, widths, unit
// length, layer ids and the content hash.
#include "basalt/artifact/glp.hpp"
#include "basalt/artifact/sha256.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

template <class T> void put(std::vector<uint8_t>& b, T v) {
    const auto n = b.size();
    b.resize(n + sizeof(T));
    std::memcpy(b.data() + n, &v, sizeof(T));
}
void put_str(std::vector<uint8_t>& b, const std::string& s) {
    put<uint64_t>(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

struct Kv {
    std::string key;
    int type;          // 4 = u32, 6 = f32, 8 = string
    uint32_t u = 0;
    float f = 0;
    std::string s;
};
Kv kv_u(const std::string& key, uint32_t u) { Kv k{key, 4, u, 0.0f, std::string()}; return k; }
Kv kv_f(const std::string& key, float f) { Kv k{key, 6, 0, f, std::string()}; return k; }
Kv kv_s(const std::string& key, const std::string& v) { Kv k{key, 8, 0, 0.0f, v}; return k; }
struct Dir {
    std::string name;
    std::vector<float> v;
};

std::vector<float> unit(int n, int seed) {
    std::vector<float> v((size_t) n);
    double s = 0;
    for (int i = 0; i < n; ++i) { v[(size_t) i] = (float) std::sin(1.0 + seed * 7.0 + i * 0.37); s += (double) v[(size_t) i] * v[(size_t) i]; }
    for (auto& x : v) x = (float) (x / std::sqrt(s));
    return v;
}

std::string content_hash(const std::vector<Dir>& dirs) {
    std::map<long, const Dir*> by;
    for (const Dir& d : dirs) by[std::strtol(d.name.c_str() + 10, nullptr, 10)] = &d;
    std::string bytes;
    for (const auto& [l, d] : by) bytes.append(reinterpret_cast<const char*>(d->v.data()), d->v.size() * 4);
    return basalt::sha256_hex(bytes);
}

std::filesystem::path write_gguf(const std::vector<Kv>& kvs, const std::vector<Dir>& dirs) {
    static int n = 0;
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u);   // "GGUF"
    put<uint32_t>(b, 3);
    put<uint64_t>(b, dirs.size());
    put<uint64_t>(b, kvs.size() + 1);
    put_str(b, "general.architecture"); put<uint32_t>(b, 8); put_str(b, "controlvector");
    for (const Kv& k : kvs) {
        put_str(b, k.key);
        put<uint32_t>(b, (uint32_t) k.type);
        if (k.type == 4) put<uint32_t>(b, k.u);
        else if (k.type == 6) put<float>(b, k.f);
        else put_str(b, k.s);
    }
    uint64_t off = 0;
    for (const Dir& d : dirs) {
        put_str(b, d.name);
        put<uint32_t>(b, 1);
        put<uint64_t>(b, d.v.size());
        put<uint32_t>(b, 0);
        put<uint64_t>(b, off);
        off += (d.v.size() * 4 + 31) / 32 * 32;
    }
    b.resize((b.size() + 31) / 32 * 32, 0);
    for (const Dir& d : dirs) {
        const size_t at = b.size();
        b.resize(at + (d.v.size() * 4 + 31) / 32 * 32, 0);
        std::memcpy(b.data() + at, d.v.data(), d.v.size() * 4);
    }
    const auto p = std::filesystem::temp_directory_path() / ("basalt_glp_test_" + std::to_string(n++) + ".gguf");
    std::ofstream(p, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), (std::streamsize) b.size());
    return p;
}

// a file as the spec writes it: three layers, width 16
struct Spec {
    std::vector<Dir> dirs{{"direction.1", unit(16, 1)}, {"direction.2", unit(16, 2)}, {"direction.3", unit(16, 3)}};
    std::vector<Kv> kvs() const {
        return {kv_u("glp.spec_version", 1), kv_s("glp.mode", "project"), kv_s("glp.hook_point", "residual_stream_post_layer"),
                kv_u("glp.rank", 1), kv_f("glp.alpha_default", 0.5f), kv_s("glp.layer_ids_zero_based", "1,2,3"),
                kv_s("glp.content_sha256", content_hash(dirs))};
    }
};

bool read(const std::vector<Kv>& kvs, const std::vector<Dir>& dirs, const std::string& mode, basalt::GlpInfo& info, std::string& err) {
    const auto p = write_gguf(kvs, dirs);
    bool ok = false;
    {
        basalt::GgufFile f(p.string());
        ok = basalt::glp_check(f, mode, info, err);
    }
    std::filesystem::remove(p);
    return ok;
}

// the spec's file with `edit` applied to its keys and tensors: refused, and the error says so
void refused(const char* what, const std::function<void(std::vector<Kv>&, std::vector<Dir>&)>& edit, const char* says,
             const std::string& mode = "project") {
    Spec s;
    auto kvs = s.kvs();
    auto dirs = s.dirs;
    edit(kvs, dirs);
    basalt::GlpInfo info;
    std::string err;
    const bool ok = read(kvs, dirs, mode, info, err);
    check(!ok && err.find(says) != std::string::npos, what);
    if (ok || err.find(says) == std::string::npos) std::printf("    error was: %s\n", err.c_str());
}
void set(std::vector<Kv>& kvs, const std::string& key, const Kv& v) {
    for (Kv& k : kvs) if (k.key == key) { k = v; k.key = key; return; }
    kvs.push_back(v);
}
void drop(std::vector<Kv>& kvs, const std::string& key) {
    for (size_t i = 0; i < kvs.size(); ++i) if (kvs[i].key == key) { kvs.erase(kvs.begin() + (long) i); return; }
}
}  // namespace

int main() {
    std::printf("taken\n");
    {
        Spec s;
        basalt::GlpInfo info;
        std::string err;
        check(read(s.kvs(), s.dirs, "project", info, err) && info.glp && info.mode == "project", "the spec's file is taken");
        check(info.has_alpha && info.alpha == 0.5, "its glp.alpha_default is read");
        check(read({}, s.dirs, "add", info, err) && !info.glp, "a plain control vector (no glp keys) passes as before");
    }
    std::printf("refused\n");
    refused("spec_version 2", [](auto& k, auto&) { set(k, "glp.spec_version", kv_u("", 2)); }, "spec_version");
    refused("a spec_version 2 key", [](auto& k, auto&) { k.push_back(kv_s("glp.layer_scales", "1")); }, "spec_version 2 key");
    refused("glp keys without spec_version", [](auto& k, auto&) { drop(k, "glp.spec_version"); }, "without glp.spec_version");
    refused("the engine's mode is not the file's", [](auto&, auto&) {}, "needs --cvec-mode project", "add");
    refused("an absent mode means add", [](auto& k, auto&) { drop(k, "glp.mode"); }, "needs --cvec-mode add");
    refused("another hook point", [](auto& k, auto&) { set(k, "glp.hook_point", kv_s("", "attn_out")); }, "hook point");
    refused("rank 2", [](auto& k, auto&) { set(k, "glp.rank", kv_u("", 2)); }, "rank");
    refused("a rank-2 tensor name", [](auto&, auto& d) { d[0].name = "direction.1.0"; }, "rank-1 files only");
    refused("direction.0", [](auto&, auto& d) { d[0].name = "direction.0"; }, "layer 0");
    refused("a tensor that is no direction", [](auto&, auto& d) { d[0].name = "bias.1"; }, "not a direction.N");
    refused("directions of two widths", [](auto&, auto& d) { d[2].v = unit(8, 3); }, "not as wide");
    refused("a direction not of unit length", [](auto& k, auto& d) {
        for (auto& x : d[1].v) x *= 2.0f;
        set(k, "glp.content_sha256", kv_s("", content_hash(d)));
    }, "not 1");
    refused("layer ids that do not match the tensors", [](auto& k, auto&) { set(k, "glp.layer_ids_zero_based", kv_s("", "1,2,4")); }, "layer_ids_zero_based");
    refused("a content hash that does not match", [](auto&, auto& d) { d[1].v[3] = -d[1].v[3]; }, "content_sha256");
    {
        Spec s;
        auto kvs = s.kvs();
        drop(kvs, "glp.content_sha256");
        basalt::GlpInfo info;
        std::string err;
        check(read(kvs, s.dirs, "project", info, err) && info.width == 16, "no content hash: taken (verifying it is optional)");
    }

    std::printf(g_fail ? "glp_test: %d FAILED\n" : "glp_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
