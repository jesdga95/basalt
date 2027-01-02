#include "pack.hpp"

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace gl {
namespace {

// The BASALTMF container (tools/model_file.py): a 64-byte header, then n_sections 128-byte entries. Single-file
// version 2 packs carry every section in this one file; the offsets below are absolute in it.
#pragma pack(push, 1)
struct BmEntry {
    char name[64];
    uint64_t offset;
    uint64_t bytes;
    uint8_t sha256[32];
    uint8_t part;
    uint8_t pad[15];
};
#pragma pack(pop)
static_assert(sizeof(BmEntry) == 128, "BASALTMF section entry is 128 bytes");

struct JErr : std::runtime_error {
    explicit JErr(const std::string& what) : std::runtime_error("pack: bad JSON: " + what) {}
};

// A scanner of just the JSON the pack's meta and tokenizer sections hold: strings with escapes (including surrogate
// pairs), numbers, true/false/null, arrays and objects. Enough for gguf_kv, the tensor table and the vocab files;
// everything else is skipped.
struct JScan {
    const char* p;
    const char* end;
    const char* begin;

    JScan(const void* base, size_t n) : p((const char*) base), end((const char*) base + n), begin((const char*) base) {}

    [[noreturn]] void fail(const std::string& what) const {
        const size_t pos = (size_t)(p - begin);
        const size_t back = pos > 24 ? pos - 24 : 0;
        std::string ctx;
        for (size_t i = back; i < pos + 24 && begin + i < end; ++i) {
            const char ch = begin[i];
            ctx += (ch >= 32 && ch < 127) ? ch : '?';
        }
        throw JErr(what + " at +" + std::to_string(pos) + ": ..." + ctx + "...");
    }

    void ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }
    char cur() {
        ws();
        if (p >= end) fail("unexpected end");
        return *p;
    }
    void expect(char c) {
        if (cur() != c) fail(std::string("expected '") + c + "'");
        ++p;
    }
    bool lit(const char* word, size_t n) {
        if ((size_t)(end - p) < n || memcmp(p, word, n) != 0) fail("bad literal");
        p += n;
        return true;
    }

    std::string str() {
        expect('"');
        std::string out;
        for (;;) {
            if (p >= end) fail("unterminated string");
            const char c = *p++;
            if (c == '"') break;
            if (c != '\\') {
                out += c;
                continue;
            }
            if (p >= end) fail("unterminated escape");
            const char e = *p++;
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    unsigned cp = hex4();
                    // A high surrogate followed by \uDCxx combines into one code point; peek without committing so a
                    // lone surrogate leaves the stream untouched.
                    if (cp >= 0xD800 && cp <= 0xDBFF && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                        unsigned lo = 0;
                        bool ok = true;
                        const char* q = p + 2;
                        for (int i = 0; i < 4; ++i) {
                            const char h = *q;
                            int d;
                            if (h >= '0' && h <= '9') d = h - '0';
                            else if (h >= 'a' && h <= 'f') d = h - 'a' + 10;
                            else if (h >= 'A' && h <= 'F') d = h - 'A' + 10;
                            else { ok = false; break; }
                            lo = lo * 16 + (unsigned) d;
                            ++q;
                        }
                        if (ok && lo >= 0xDC00 && lo <= 0xDFFF) {
                            p = q;
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        }
                    }
                    if (cp < 0x80) {
                        out += (char) cp;
                    } else if (cp < 0x800) {
                        out += (char)(0xC0 | (cp >> 6));
                        out += (char)(0x80 | (cp & 63));
                    } else if (cp < 0x10000) {
                        out += (char)(0xE0 | (cp >> 12));
                        out += (char)(0x80 | ((cp >> 6) & 63));
                        out += (char)(0x80 | (cp & 63));
                    } else {
                        out += (char)(0xF0 | (cp >> 18));
                        out += (char)(0x80 | ((cp >> 12) & 63));
                        out += (char)(0x80 | ((cp >> 6) & 63));
                        out += (char)(0x80 | (cp & 63));
                    }
                    break;
                }
                default: fail("bad escape");
            }
        }
        return out;
    }

    unsigned hex4() {
        if (end - p < 4) fail("short \\u escape");
        unsigned v = 0;
        for (int i = 0; i < 4; ++i) v = v * 16 + (unsigned) hex1(*p++);
        return v;
    }
    static int hex1(char h) {
        if (h >= '0' && h <= '9') return h - '0';
        if (h >= 'a' && h <= 'f') return h - 'a' + 10;
        if (h >= 'A' && h <= 'F') return h - 'A' + 10;
        throw JErr("bad hex digit");
    }

    /// Scans one number. Integers come back as i, anything with a fraction or exponent as f.
    void number(int64_t& i, double& f, bool& is_float) {
        const char* start = p;
        ws();
        if (p < end && (*p == '-' || *p == '+')) ++p;
        bool digits = false, floaty = false;
        while (p < end && ((*p >= '0' && *p <= '9'))) { ++p; digits = true; }
        if (p < end && *p == '.') { floaty = true; ++p; while (p < end && *p >= '0' && *p <= '9') { ++p; digits = true; } }
        if (digits && p < end && (*p == 'e' || *p == 'E')) {
            floaty = true;
            ++p;
            if (p < end && (*p == '-' || *p == '+')) ++p;
            while (p < end && *p >= '0' && *p <= '9') ++p;
        }
        if (!digits) fail("bad number");
        const std::string tok(start, p);
        if (floaty) {
            f = strtod(tok.c_str(), nullptr);
            is_float = true;
        } else {
            i = (int64_t) strtoll(tok.c_str(), nullptr, 10);
            is_float = false;
        }
    }

    void skip() {
        const char c = cur();
        if (c == '"') { str(); return; }
        if (c == '{' || c == '[') {
            const char close = c == '{' ? '}' : ']';
            ++p;
            ws();
            if (p < end && *p == close) { ++p; return; }
            for (;;) {
                if (c == '{') { str(); expect(':'); }
                skip();
                ws();
                if (p >= end) fail("unterminated container");
                if (*p == ',') { ++p; continue; }
                if (*p == close) { ++p; return; }
                fail("bad container");
            }
        }
        if (c == 't') { lit("true", 4); return; }
        if (c == 'f') { lit("false", 5); return; }
        if (c == 'n') { lit("null", 4); return; }
        int64_t i; double f; bool fl;
        number(i, f, fl);
    }
};

Value value_from_scan(JScan& s) {
    Value v;
    const char c = s.cur();
    if (c == '"') {
        v.type = 8;
        v.s = s.str();
    } else if (c == 't' || c == 'f') {
        v.i = 0;
        if (c == 't') { s.lit("true", 4); v.i = 1; } else s.lit("false", 5);
    } else if (c == 'n') {
        s.lit("null", 4);
        v.i = 0;
    } else if (c == '[') {
        v.is_array = true;
        ++s.p;
        s.ws();
        if (s.p < s.end && *s.p == ']') { ++s.p; return v; }
        for (;;) {
            int64_t i; double f; bool fl;
            const char ec = s.cur();
            if (ec == 't' || ec == 'f') {
                v.ia.push_back(0);
                if (ec == 't') { s.lit("true", 4); v.ia.back() = 1; } else s.lit("false", 5);
            } else if (ec == '"' || ec == '{' || ec == '[' || ec == 'n') {
                // Nested structures and strings inside arrays do not occur in the pack's KV; skip them as ints.
                s.skip();
                v.ia.push_back(0);
            } else {
                s.number(i, f, fl);
                if (fl) v.fa.push_back(f);
                else v.ia.push_back(i);
            }
            s.ws();
            if (s.p >= s.end) s.fail("unterminated array");
            if (*s.p == ',') { ++s.p; continue; }
            if (*s.p == ']') { ++s.p; break; }
            s.fail("bad array");
        }
    } else if (c == '{') {
        s.skip();  // nested objects do not occur in the pack's KV as values we read
        v.i = 0;
    } else {
        int64_t i; double f; bool fl;
        s.number(i, f, fl);
        if (fl) { v.type = 6; v.f = f; } else { v.i = i; }
    }
    return v;
}

}  // namespace

bool Pack::is_pack_file(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    char magic[8];
    const ssize_t got = ::read(fd, magic, 8);
    ::close(fd);
    return got == 8 && memcmp(magic, "BASALTMF", 8) == 0;
}

Pack::Pack(const std::string& path) {
    try {
        map_file(path);
        parse_pack();
    } catch (...) {
        if (map_) ::munmap(map_, size_);
        map_ = nullptr;
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
        throw;
    }
}

void Pack::parse_pack() {
    if (size_ < 64 || memcmp(map_, "BASALTMF", 8) != 0) throw std::runtime_error("pack: bad magic in " + path_);
    uint32_t version, n_sections;
    uint64_t file_bytes;
    memcpy(&version, (const uint8_t*) map_ + 8, 4);
    memcpy(&n_sections, (const uint8_t*) map_ + 12, 4);
    memcpy(&file_bytes, (const uint8_t*) map_ + 16, 8);
    if (version != 2) throw std::runtime_error("pack: only single-file version 2 is read (got " + std::to_string(version) + ")");
    if (size_ < 64 + (size_t) n_sections * sizeof(BmEntry)) throw std::runtime_error("pack: truncated section table");

    const BmEntry* entries = (const BmEntry*)((const uint8_t*) map_ + 64);
    const BmEntry* gguf = nullptr;
    const BmEntry* meta = nullptr;
    const BmEntry* vocab = nullptr;
    const BmEntry* token_type = nullptr;
    for (uint32_t i = 0; i < n_sections; ++i) {
        const BmEntry& e = entries[i];
        char name[64];
        memcpy(name, e.name, 64);
        name[63] = 0;
        if (e.offset + e.bytes > size_) throw std::runtime_error(std::string("pack: section ") + name + " runs past end of file");
        if (!strcmp(name, "gguf")) gguf = &e;
        else if (!strcmp(name, "meta")) meta = &e;
        else if (!strcmp(name, "tokenizer/vocab.json")) vocab = &e;
        else if (!strcmp(name, "tokenizer/token_type.json")) token_type = &e;
    }
    if (!gguf || !meta) throw std::runtime_error("pack: no gguf or meta section");
    const uint8_t* gguf_base = (const uint8_t*) map_ + gguf->offset;

    // meta: gguf_kv into the accessors' KV, the tensor table into tensors.
    {
        JScan s(meta->bytes ? (const uint8_t*) map_ + meta->offset : nullptr, meta->bytes);
        s.expect('{');
        for (;;) {
            s.ws();
            if (s.p >= s.end) s.fail("unterminated meta object");
            if (*s.p == '}') { ++s.p; break; }
            const std::string key = s.str();
            s.expect(':');
            if (key == "gguf_kv") {
                s.expect('{');
                for (;;) {
                    s.ws();
                    if (s.p >= s.end) s.fail("unterminated gguf_kv");
                    if (*s.p == '}') { ++s.p; break; }
                    const std::string k = s.str();
                    s.expect(':');
                    kv_[k] = value_from_scan(s);
                    s.ws();
                    if (s.p < s.end && *s.p == ',') ++s.p;
                }
            } else if (key == "tensors") {
                s.expect('{');
                for (;;) {
                    s.ws();
                    if (s.p >= s.end) s.fail("unterminated tensor table");
                    if (*s.p == '}') { ++s.p; break; }
                    const std::string name = s.str();
                    s.expect(':');
                    s.expect('{');
                    Tensor t;
                    t.name = name;
                    int64_t type_id = 0, bytes = -1, offset = -1;
                    std::vector<int64_t> shape;
                    for (;;) {
                        s.ws();
                        if (s.p >= s.end) s.fail("unterminated tensor entry");
                        if (*s.p == '}') { ++s.p; break; }
                        const std::string fk = s.str();
                        s.expect(':');
                        if (fk == "type_id") {
                            int64_t i; double f; bool fl;
                            s.number(i, f, fl);
                            type_id = i;
                        } else if (fk == "shape") {
                            s.expect('[');
                            s.ws();
                            if (s.p < s.end && *s.p == ']') ++s.p;
                            while (s.p < s.end && *s.p != ']') {
                                int64_t i; double f; bool fl;
                                s.number(i, f, fl);
                                shape.push_back(i);
                                s.ws();
                                if (s.p < s.end && *s.p == ',') ++s.p;
                            }
                            if (s.p < s.end) ++s.p;  // ']'
                        } else if (fk == "bytes" || fk == "offset") {
                            int64_t i; double f; bool fl;
                            s.number(i, f, fl);
                            if (fk == "bytes") bytes = i; else offset = i;
                        } else {
                            s.skip();
                        }
                        s.ws();
                        if (s.p < s.end && *s.p == ',') ++s.p;
                    }
                    if (bytes < 0 || offset < 0 || shape.empty() || shape.size() > 4)
                        throw std::runtime_error("pack: bad tensor entry " + name);
                    if ((uint64_t) offset + (uint64_t) bytes > gguf->bytes)
                        throw std::runtime_error("pack: tensor " + name + " runs past the gguf section");
                    t.type = (uint32_t) type_id;
                    t.n_dims = (int) shape.size();
                    for (size_t d = 0; d < shape.size(); ++d) t.ne[d] = shape[d];
                    t.offset = gguf->offset + (uint64_t) offset;
                    t.data = gguf_base + offset;
                    t.nbytes = (size_t) bytes;
                    tensors_[name] = std::move(t);
                    s.ws();
                    if (s.p < s.end && *s.p == ',') ++s.p;
                }
            } else {
                s.skip();
            }
            s.ws();
            if (s.p < s.end && *s.p == ',') ++s.p;
        }
    }

    // The tokenizer sections: the vocabulary in id order and each token's type, as a GGUF's tokenizer arrays carry them.
    if (vocab) {
        JScan s((const uint8_t*) map_ + vocab->offset, vocab->bytes);
        std::vector<std::pair<int64_t, std::string>> pairs;
        int64_t max_id = -1;
        s.expect('{');
        for (;;) {
            s.ws();
            if (s.p >= s.end) s.fail("unterminated vocab");
            if (*s.p == '}') { ++s.p; break; }
            std::string tok = s.str();
            s.expect(':');
            int64_t i; double f; bool fl;
            s.number(i, f, fl);
            pairs.emplace_back(i, std::move(tok));
            if (i > max_id) max_id = i;
            s.ws();
            if (s.p < s.end && *s.p == ',') ++s.p;
        }
        Value v;
        v.is_array = true;
        v.sa.resize((size_t) max_id + 1);
        for (auto& pr : pairs) v.sa[(size_t) pr.first] = std::move(pr.second);
        kv_["tokenizer.ggml.tokens"] = std::move(v);
    }
    if (token_type) {
        JScan s((const uint8_t*) map_ + token_type->offset, token_type->bytes);
        Value v;
        v.is_array = true;
        s.expect('[');
        s.ws();
        while (s.p < s.end && *s.p != ']') {
            int64_t i; double f; bool fl;
            s.number(i, f, fl);
            v.ia.push_back(i);
            s.ws();
            if (s.p < s.end && *s.p == ',') ++s.p;
        }
        if (s.p < s.end) ++s.p;
        kv_["tokenizer.ggml.token_type"] = std::move(v);
    }
}

}  // namespace gl