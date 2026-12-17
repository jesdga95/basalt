// tests/artifact/cvec_files.hpp - synthetic control vector GGUF files for the GLP reader's and the loader's tests: keys
// of the three scalar kinds, F32 `direction.N` tensors, written to a temporary file.
#pragma once

#include "basalt/artifact/sha256.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace cvec_files {

template <class T> void put(std::vector<uint8_t>& b, T v) {
    const auto n = b.size();
    b.resize(n + sizeof(T));
    std::memcpy(b.data() + n, &v, sizeof(T));
}
inline void put_str(std::vector<uint8_t>& b, const std::string& s) {
    put<uint64_t>(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

struct Kv {
    std::string key;
    int type;          // 4 = u32, 6 = f32, 7 = bool, 8 = string, 12 = f64
    uint32_t u = 0;
    float f = 0;
    std::string s;
    double d = 0;
};
inline Kv kv_u(const std::string& key, uint32_t u) { Kv k{key, 4, u, 0.0f, std::string()}; return k; }
inline Kv kv_f(const std::string& key, float f) { Kv k{key, 6, 0, f, std::string()}; return k; }
inline Kv kv_b(const std::string& key, bool b) { Kv k{key, 7, b ? 1u : 0u, 0.0f, std::string()}; return k; }
inline Kv kv_s(const std::string& key, const std::string& v) { Kv k{key, 8, 0, 0.0f, v}; return k; }
inline Kv kv_d(const std::string& key, double d) { Kv k{key, 12, 0, 0.0f, std::string(), d}; return k; }
struct Dir {
    std::string name;
    std::vector<float> v;
};

/// A unit vector of n elements, different for each seed.
inline std::vector<float> unit(int n, int seed) {
    std::vector<float> v((size_t) n);
    double s = 0;
    for (int i = 0; i < n; ++i) { v[(size_t) i] = (float) std::sin(1.0 + seed * 7.0 + i * 0.37); s += (double) v[(size_t) i] * v[(size_t) i]; }
    for (auto& x : v) x = (float) (x / std::sqrt(s));
    return v;
}

/// glp.content_sha256 of `dirs`: their bytes in layer order.
inline std::string content_hash(const std::vector<Dir>& dirs) {
    std::map<long, const Dir*> by;
    for (const Dir& d : dirs) by[std::strtol(d.name.c_str() + 10, nullptr, 10)] = &d;
    std::string bytes;
    for (const auto& [l, d] : by) bytes.append(reinterpret_cast<const char*>(d->v.data()), d->v.size() * 4);
    return basalt::sha256_hex(bytes);
}

/// A control vector GGUF (general.architecture "controlvector") with `kvs` and `dirs`, in the temporary folder.
inline std::filesystem::path write_gguf(const std::vector<Kv>& kvs, const std::vector<Dir>& dirs) {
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
        else if (k.type == 7) put<uint8_t>(b, (uint8_t) k.u);
        else if (k.type == 12) put<double>(b, k.d);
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
    const auto p = std::filesystem::temp_directory_path() / ("basalt_cvec_files_" + std::to_string(n++) + ".gguf");
    std::ofstream(p, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), (std::streamsize) b.size());
    return p;
}

/// A GLP file as the spec writes it (spec_version 1, rank 1, project at residual_stream_post_layer, layer ids and
/// hash) over `dirs`, with `alpha` as glp.alpha_default.
inline std::vector<Kv> glp_keys(const std::vector<Dir>& dirs, float alpha, const std::string& mode = "project") {
    std::map<long, int> layers;
    for (const Dir& x : dirs) layers[std::strtol(x.name.c_str() + 10, nullptr, 10)] = 1;
    std::string ids;
    for (const auto& [l, one] : layers) ids += (ids.empty() ? "" : ",") + std::to_string(l);
    return {kv_u("glp.spec_version", 1), kv_s("glp.mode", mode), kv_s("glp.hook_point", "residual_stream_post_layer"),
            kv_u("glp.rank", 1), kv_f("glp.alpha_default", alpha), kv_s("glp.layer_ids_zero_based", ids),
            kv_s("glp.content_sha256", content_hash(dirs))};
}

}  // namespace cvec_files
