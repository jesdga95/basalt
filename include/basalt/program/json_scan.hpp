// include/basalt/program/json_scan.hpp - a small forward scanner over JSON text, and UTF-8 helpers.
// Reads the flat shapes the pack's tokenizer files use (an object of string -> integer, an array of integers).
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>

namespace basalt::program::json {

inline void put_utf8(std::string& s, uint32_t c) {
    if (c < 0x80) s += (char) c;
    else if (c < 0x800) { s += (char) (0xC0 | (c >> 6)); s += (char) (0x80 | (c & 0x3F)); }
    else if (c < 0x10000) { s += (char) (0xE0 | (c >> 12)); s += (char) (0x80 | ((c >> 6) & 0x3F)); s += (char) (0x80 | (c & 0x3F)); }
    else { s += (char) (0xF0 | (c >> 18)); s += (char) (0x80 | ((c >> 12) & 0x3F)); s += (char) (0x80 | ((c >> 6) & 0x3F)); s += (char) (0x80 | (c & 0x3F)); }
}

// the next code point of valid UTF-8 at s[i] (a stray byte is its own value)
inline uint32_t next_cp(std::string_view s, size_t& i) {
    const uint8_t c = (uint8_t) s[i++];
    int extra = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : c >= 0xC0 ? 1 : 0;
    uint32_t v = extra == 3 ? c & 0x07 : extra == 2 ? c & 0x0F : extra == 1 ? c & 0x1F : c;
    while (extra-- > 0 && i < s.size()) v = (v << 6) | ((uint8_t) s[i++] & 0x3F);
    return v;
}

struct Scan {
    std::string_view s;
    size_t i = 0;

    static size_t scan_str_run(const char* data, size_t pos, size_t n) {
        if constexpr (std::endian::native == std::endian::little) {
            while (n - pos >= 8) {
                uint64_t w = 0;
                std::memcpy(&w, data + pos, 8);
                const uint64_t q = w ^ 0x2222222222222222ull;
                const uint64_t b = w ^ 0x5C5C5C5C5C5C5C5Cull;
                const uint64_t m =
                    (((q - 0x0101010101010101ull) & ~q) | ((b - 0x0101010101010101ull) & ~b)) & 0x8080808080808080ull;
                if (m != 0) return pos + (size_t) (std::countr_zero(m) >> 3);
                pos += 8;
            }
        }
        while (pos < n && data[pos] != '"' && data[pos] != '\\') ++pos;
        return pos;
    }

    bool finish_escaped_str(std::string& out);

    void ws() {
        const char* const data = s.data();
        const size_t n = s.size();
        while (i < n) {
            const unsigned char c = (unsigned char) data[i];
            if (c > ' ' || (c != ' ' && c != '\n' && c != '\t' && c != '\r')) break;
            ++i;
        }
    }
    bool eat(char c) {
        if (i < s.size() && s[i] == c) { ++i; return true; }
        ws();
        if (i < s.size() && s[i] == c) { ++i; return true; }
        return false;
    }
    bool str(std::string& out);
    bool str_view(std::string_view& out, std::string& scratch);
    bool integer(int64_t& v);
};

}  // namespace basalt::program::json
