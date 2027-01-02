// tests/core/mongrelkv_test_support.hpp - Shared helpers for MongrelKV C++ host unit & conformance suites.
#pragma once

#include "basalt/core/mongrelkv.hpp"

#include <mongrelkv.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace basalt::mongrelkv_test {

namespace fs = std::filesystem;

inline int& failures() {
    static int n = 0;
    return n;
}

inline void fail(const std::string& msg) {
    ++failures();
    std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
}

#define MK_CHECK(cond, msg)                                                                           \
    do {                                                                                              \
        if (!(cond)) basalt::mongrelkv_test::fail(std::string(__FILE__) + ":" +                       \
                                                  std::to_string(__LINE__) + ": " + (msg));           \
    } while (0)

inline std::string to_hex_lower(const uint8_t* p, size_t n) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(n * 2, '\0');
    for (size_t i = 0; i < n; ++i) {
        out[i * 2] = kHex[p[i] >> 4];
        out[i * 2 + 1] = kHex[p[i] & 0xF];
    }
    return out;
}

inline std::string sha256_hex(const void* data, size_t len) {
    uint8_t digest[32] = {};
    mk_sha256(static_cast<const uint8_t*>(data), len, digest);
    return to_hex_lower(digest, 32);
}

inline std::string crc32_hex(const void* data, size_t len) {
    uint32_t c = mk_crc32(static_cast<const uint8_t*>(data), len);
    char buf[16];
    std::snprintf(buf, sizeof buf, "%08x", (unsigned) c);
    return std::string(buf);
}

inline bool read_all_bytes(const fs::path& p, std::vector<uint8_t>& out) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    const auto sz = f.tellg();
    if (sz < 0) return false;
    f.seekg(0, std::ios::beg);
    out.resize((size_t) sz);
    if (sz > 0) f.read(reinterpret_cast<char*>(out.data()), sz);
    return f.good() || f.eof();
}

inline void write_all_bytes(const fs::path& p, const void* data, size_t len) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(data), (std::streamsize) len);
    MK_CHECK(f.good(), "write_all_bytes failed: " + p.string());
}

inline void write_text(const fs::path& p, const std::string& text) {
    write_all_bytes(p, text.data(), text.size());
}

inline std::string b64_encode(const std::vector<uint8_t>& in) {
    static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((in.size() + 2) / 3) * 4);
    for (size_t i = 0; i < in.size(); i += 3) {
        uint32_t v = ((uint32_t) in[i]) << 16;
        if (i + 1 < in.size()) v |= ((uint32_t) in[i + 1]) << 8;
        if (i + 2 < in.size()) v |= (uint32_t) in[i + 2];
        out.push_back(kTab[(v >> 18) & 0x3F]);
        out.push_back(kTab[(v >> 12) & 0x3F]);
        out.push_back(i + 1 < in.size() ? kTab[(v >> 6) & 0x3F] : '=');
        out.push_back(i + 2 < in.size() ? kTab[v & 0x3F] : '=');
    }
    return out;
}

inline fs::path find_conformance_dir() {
    if (const char* env = std::getenv("MONGRELKV_CONFORMANCE_DIR")) {
        if (env[0] != '\0' && fs::is_directory(env)) return fs::path(env);
    }
    if (const char* env = std::getenv("MONGRELKV_DIR")) {
        fs::path cand = fs::path(env) / "conformance";
        if (fs::is_directory(cand)) return cand;
    }
#ifdef BASALT_MONGRELKV_CONFORMANCE_DIR
    if (BASALT_MONGRELKV_CONFORMANCE_DIR[0] != '\0' && fs::is_directory(BASALT_MONGRELKV_CONFORMANCE_DIR)) {
        return fs::path(BASALT_MONGRELKV_CONFORMANCE_DIR);
    }
#endif
    fs::path cur = fs::current_path();
    for (int depth = 0; depth < 6; ++depth) {
        for (const fs::path& cand : {
                 cur / "mongrelkv" / "conformance",
                 cur.parent_path() / "mongrelkv" / "conformance",
                 cur / "MongrelKV" / "conformance",
                 cur.parent_path() / "MongrelKV" / "conformance",
                 cur / "build" / "_deps" / "mongrelkv-src" / "conformance",
                 cur / "_deps" / "mongrelkv-src" / "conformance",
             }) {
            if (fs::is_directory(cand)) return cand;
        }
        if (!cur.has_parent_path() || cur == cur.parent_path()) break;
        cur = cur.parent_path();
    }
    return {};
}

void test_security_adversarial(const fs::path& conf_dir);

}  // namespace basalt::mongrelkv_test
