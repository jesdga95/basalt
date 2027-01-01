// src/program/json_scan.cpp - the request line's JSON scanner (json_scan.hpp).
#include "basalt/program/json_scan.hpp"

namespace basalt::program::json {

bool Scan::finish_escaped_str(std::string& out) {
    const char* const data = s.data();
    const size_t n = s.size();
    for (;;) {
        if (++i >= n) return false;
        const char e = data[i++];
        switch (e) {
            case 'n': out += '\n'; break;
            case 't': out += '\t'; break;
            case 'r': out += '\r'; break;
            case 'b': out += '\b'; break;
            case 'f': out += '\f'; break;
            case 'u': {
                auto hex4 = [&](uint32_t& hex_val) {
                    if (n - i < 4) return false;
                    hex_val = 0;
                    for (int k = 0; k < 4; ++k) {
                        const char h = data[i + (size_t) k];
                        const int d = h >= '0' && h <= '9' ? h - '0' : h >= 'a' && h <= 'f' ? h - 'a' + 10 : h >= 'A' && h <= 'F' ? h - 'A' + 10 : -1;
                        if (d < 0) return false;
                        hex_val = hex_val * 16 + (uint32_t) d;
                    }
                    i += 4;
                    return true;
                };
                uint32_t v = 0;
                if (!hex4(v)) return false;
                if (v >= 0xD800 && v < 0xDC00 && n - i >= 2 && data[i] == '\\' && data[i + 1] == 'u') {
                    const size_t save = i;
                    i += 2;
                    uint32_t lo = 0;
                    if (!hex4(lo)) return false;
                    if (lo >= 0xDC00 && lo < 0xE000) v = 0x10000 + ((v - 0xD800) << 10) + (lo - 0xDC00);
                    else i = save;
                }
                put_utf8(out, v);
                break;
            }
            default: out += e; break;   // " \ /
        }
        const size_t run_start = i;
        i = scan_str_run(data, i, n);
        if (i >= n) return false;
        if (i > run_start) out.append(data + run_start, i - run_start);
        if (data[i] == '"') {
            ++i;
            return true;
        }
    }
}

bool Scan::str(std::string& out) {
    const char* const data = s.data();
    const size_t n = s.size();
    if (i < n && data[i] != '"') ws();
    if (i >= n || data[i] != '"') return false;
    ++i;
    const size_t start = i;
    i = scan_str_run(data, i, n);
    if (i >= n) { out.clear(); return false; }
    out.assign(data + start, i - start);
    if (data[i] == '"') { ++i; return true; }
    return finish_escaped_str(out);
}

bool Scan::str_view(std::string_view& out, std::string& scratch) {
    const char* const data = s.data();
    const size_t n = s.size();
    if (i < n && data[i] != '"') ws();
    if (i >= n || data[i] != '"') return false;
    ++i;
    const size_t start = i;
    i = scan_str_run(data, i, n);
    if (i >= n) return false;
    if (data[i] == '"') {
        out = std::string_view(data + start, i - start);
        ++i;
        return true;
    }
    scratch.assign(data + start, i - start);
    if (!finish_escaped_str(scratch)) return false;
    out = scratch;
    return true;
}

bool Scan::integer(int64_t& v) {
    const char* const data = s.data();
    const size_t n = s.size();
    if (i < n && (unsigned) (unsigned char) data[i] - (unsigned) '0' > 9u) ws();
    const size_t b = i;
    uint64_t acc = 0;
    while (i < n) {
        const unsigned d = (unsigned) (unsigned char) data[i] - (unsigned) '0';
        if (d > 9u) break;
        if (acc > ((uint64_t) INT64_MAX - d) / 10u) return false;
        acc = acc * 10u + d;
        ++i;
    }
    if (i == b) return false;
    v = (int64_t) acc;
    return true;
}

}  // namespace basalt::program::json
