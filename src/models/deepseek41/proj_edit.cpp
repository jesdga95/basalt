// src/models/deepseek41/proj_edit.cpp - the --proj-edit .npz reader: an uncompressed ZIP of .npy arrays, parsed with
// no third-party code. Only what the edit needs is read: the two STORED entries (Q.npy, scales.npy), their .npy
// v1.0/v2.0/v3.0 headers (little-endian float32, either fortran_order) and their payloads, checked against the
// model's geometry and finite throughout.
#include "models/deepseek41/proj_edit.hpp"

#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace basalt::models::deepseek41 {
namespace {

/// The most a projection edit file may be: the edit's own arrays are small (a rank-2 Q over 5120 is 40 KiB).
constexpr uint64_t kMaxBytes = 64ull << 20;

// The ZIP fixed parts this reader needs (PKZIP's appnote): the end-of-central-directory record, a central directory
// entry and a local file header. An uncompressed .npz stores every entry as it is (method 0), so the central
// directory's sizes are the whole truth; a data-descriptor entry (flag bit 3) zeroes its local header's size fields,
// and this reader never reads them.
constexpr uint32_t kEOCDSig = 0x06054b50u;   // PK\x05\x06
constexpr uint32_t kCENTSig = 0x02014b50u;   // PK\x01\x02
constexpr uint32_t kLOCSig = 0x04034b50u;    // PK\x03\x04
constexpr size_t kEOCDBytes = 22, kCENTBytes = 46, kLOCBytes = 30;

uint16_t rd16(const uint8_t* p) { return (uint16_t) (p[0] | ((uint32_t) p[1] << 8)); }
uint32_t rd32(const uint8_t* p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}
bool digit(char c) { return c >= '0' && c <= '9'; }

/// One little-endian float32 of a payload: the .npz can put it at any byte offset, so it is read with memcpy,
/// never through a float pointer (which would demand an alignment the bytes do not promise).
float npy_f32(const uint8_t* p) {
    float v;
    std::memcpy(&v, p, 4);
    return v;
}

/// One central directory entry: its name, its compression method, the payload's size and where it starts.
struct ZipEntry {
    std::string name;
    uint16_t method = 0;
    uint64_t size = 0;
    uint64_t data_off = 0;
};

/// The .npy header's facts this reader needs, and the length of the whole header (its 10-byte prefix included).
struct NpyHeader {
    bool fortran_order = false;
    std::vector<int64_t> shape;
    uint64_t total = 0;
};

/// The end-of-central-directory record: the last signature in the file whose comment length closes the file.
const uint8_t* find_eocd(const std::vector<uint8_t>& f, std::string& err) {
    if (f.size() < kEOCDBytes) {
        err = "the file is too small to be a .npz";
        return nullptr;
    }
    const size_t last = f.size() - kEOCDBytes;
    const size_t first = f.size() > kEOCDBytes + 65536 ? f.size() - kEOCDBytes - 65536 : 0;
    for (size_t p = last + 1; p-- > first;) {
        if (rd32(&f[p]) != kEOCDSig) continue;
        if (p + kEOCDBytes + rd16(&f[p + 20]) != f.size()) continue;   // a signature inside a comment
        return &f[p];
    }
    err = "no end-of-central-directory record: not a .npz (save it uncompressed with np.savez)";
    return nullptr;
}

bool ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

/// The position just past a dict key's ':', for either quoting style.
bool dict_at(const std::string& d, const char* key, size_t& pos, std::string& err) {
    const std::string k = std::string("'") + key + "'";
    size_t p = d.find(k);
    if (p == std::string::npos) p = d.find(std::string("\"") + key + "\"");
    if (p == std::string::npos) {
        err = std::string("the .npy header holds no '") + key + "'";
        return false;
    }
    p += k.size();
    while (p < d.size() && ws(d[p])) ++p;
    if (p >= d.size() || d[p] != ':') {
        err = std::string("the .npy header's '") + key + "' has no value";
        return false;
    }
    ++p;
    while (p < d.size() && ws(d[p])) ++p;
    pos = p;
    return true;
}

bool quoted(const std::string& d, size_t pos, std::string& out, std::string& err) {
    if (pos >= d.size() || (d[pos] != '\'' && d[pos] != '"')) {
        err = "the .npy header's value is not a quoted string";
        return false;
    }
    const size_t e = d.find(d[pos], pos + 1);
    if (e == std::string::npos) {
        err = "the .npy header's quoted string is not closed";
        return false;
    }
    out = d.substr(pos + 1, e - pos - 1);
    return true;
}

/// The .npy array at `d` (its whole bytes, header and payload): the dict's descr, fortran_order and shape.
bool parse_npy(const uint8_t* d, size_t bytes, std::string& descr, NpyHeader& h, std::string& err) {
    if (bytes < 10 || std::memcmp(d, "\x93NUMPY", 6) != 0) {
        err = "no \\x93NUMPY magic: not a .npy array";
        return false;
    }
    const int major = d[6];
    if (d[7] != 0 || (major != 1 && major != 2 && major != 3)) {
        err = "unsupported .npy version " + std::to_string(major) + "." + std::to_string(d[7]);
        return false;
    }
    // v1.0 counts its header length in 16 bits and starts the dict at byte 10; v2.0 and v3.0 in 32 bits, at byte 12
    const size_t prefix = major == 1 ? 10 : 12;
    if (bytes < prefix) {
        err = "the .npy header runs past the array's bytes";
        return false;
    }
    const uint64_t hlen = major == 1 ? rd16(d + 8) : rd32(d + 8);
    if (hlen > bytes - prefix) {
        err = "the .npy header runs past the array's bytes";
        return false;
    }
    h.total = prefix + hlen;
    const std::string dict((const char*) d + prefix, (size_t) hlen);
    size_t pos = 0;
    if (!dict_at(dict, "descr", pos, err) || !quoted(dict, pos, descr, err)) return false;
    if (!dict_at(dict, "fortran_order", pos, err)) return false;
    auto bool_end = [&](size_t e) { return e == dict.size() || ws(dict[e]) || dict[e] == ',' || dict[e] == '}'; };
    if (dict.compare(pos, 4, "True") == 0 && bool_end(pos + 4)) {
        h.fortran_order = true;
    } else if (dict.compare(pos, 5, "False") == 0 && bool_end(pos + 5)) {
        h.fortran_order = false;
    } else {
        err = "the .npy header's fortran_order is neither True nor False";
        return false;
    }
    if (!dict_at(dict, "shape", pos, err)) return false;
    if (pos >= dict.size() || dict[pos] != '(') {
        err = "the .npy header's shape is not a tuple";
        return false;
    }
    ++pos;
    while (true) {
        while (pos < dict.size() && (dict[pos] == ' ' || dict[pos] == ',')) ++pos;
        if (pos >= dict.size()) {
            err = "the .npy header's shape tuple is not closed";
            return false;
        }
        if (dict[pos] == ')') break;
        if (!digit(dict[pos])) {
            err = "the .npy header's shape holds a non-digit";
            return false;
        }
        int64_t v = 0;
        int digits = 0;
        while (pos < dict.size() && digit(dict[pos])) {
            if (++digits > 10) {   // ten digits pass any model's dimensions; more only overflows the accumulator
                err = "the .npy header's shape holds a number too long";
                return false;
            }
            v = v * 10 + (dict[pos] - '0');
            ++pos;
        }
        h.shape.push_back(v);
    }
    return true;
}

/// The entry `name` of the file: found in the central directory with its payload inside the file, null with `err`.
const ZipEntry* find_entry(const std::vector<uint8_t>& f, const std::vector<ZipEntry>& entries, const char* name,
                           std::string& err) {
    for (const ZipEntry& ze : entries) {
        if (ze.name != name) continue;
        if (ze.data_off + ze.size > f.size()) {
            err = std::string(name) + ": the entry's bytes run past the file (truncated)";
            return nullptr;
        }
        return &ze;
    }
    err = std::string("the .npz has no ") + name + " entry";
    return nullptr;
}

}  // namespace

int ProjEdit::active_attn_layers() const {
    int n = 0;
    for (float v : attn_scales)
        if (v != 0.0f) ++n;
    return n;
}

int ProjEdit::active_shared_layers() const {
    int n = 0;
    for (float v : shared_scales)
        if (v != 0.0f) ++n;
    return n;
}

bool load_proj_edit(const std::string& path, int n_embd, int n_layers, ProjEdit& out, std::string& err) {
    out = ProjEdit();
    if (n_embd <= 0 || n_layers <= 0) {
        err = "invalid model geometry for --proj-edit";
        return false;
    }
    uint64_t bytes = 0;
    if (!platform::file_size(path, bytes)) {
        err = "cannot open --proj-edit " + path;
        return false;
    }
    if (bytes > kMaxBytes) {
        err = "--proj-edit " + path + ": larger than the 64 MiB cap";
        return false;
    }
    std::FILE* f = platform::open_file_utf8(path, "rb");
    if (f == nullptr) {
        err = "cannot open --proj-edit " + path;
        return false;
    }
    std::vector<uint8_t> buf((size_t) bytes);
    const size_t got = bytes ? std::fread(buf.data(), 1, (size_t) bytes, f) : 0;
    std::fclose(f);
    if (got != bytes) {
        err = "--proj-edit " + path + ": the file changed size while reading it";
        return false;
    }

    // the ZIP: the end-of-central-directory record, then the central directory it names
    const uint8_t* eocd = find_eocd(buf, err);
    if (eocd == nullptr) return false;
    const uint16_t disk = rd16(eocd + 4), cd_disk = rd16(eocd + 6);
    const uint16_t n_this = rd16(eocd + 8), n_total = rd16(eocd + 10);
    const uint32_t cd_size = rd32(eocd + 12), cd_off = rd32(eocd + 16);
    if (disk != 0 || cd_disk != 0 || n_this != n_total) {
        err = "the .npz is a multi-disk archive";
        return false;
    }
    if (n_total == 0xffffu || cd_size == 0xffffffffu || cd_off == 0xffffffffu) {
        err = "ZIP64 .npz archives are not supported";
        return false;
    }
    if ((uint64_t) cd_off + cd_size > buf.size()) {
        err = "the central directory runs past the file";
        return false;
    }
    const size_t cd_end = (size_t) cd_off + (size_t) cd_size;
    std::vector<ZipEntry> entries;
    size_t p = cd_off;
    for (uint16_t i = 0; i < n_total; ++i) {
        if (p + kCENTBytes > cd_end || rd32(&buf[p]) != kCENTSig) {
            err = "the central directory holds no entry signature";
            return false;
        }
        const uint16_t fnlen = rd16(&buf[p + 28]), exlen = rd16(&buf[p + 30]), cmlen = rd16(&buf[p + 32]);
        if (p + kCENTBytes + (size_t) fnlen + exlen + cmlen > cd_end) {
            err = "a central directory entry runs past the file";
            return false;
        }
        ZipEntry ze;
        ze.method = rd16(&buf[p + 10]);
        const uint32_t comp_size = rd32(&buf[p + 20]);
        ze.size = rd32(&buf[p + 24]);
        if (ze.method == 0 && comp_size != ze.size) {
            err = "a STORED central directory entry has mismatched compressed and uncompressed sizes";
            return false;
        }
        ze.name.assign((const char*) &buf[p + kCENTBytes], fnlen);
        const uint32_t local = rd32(&buf[p + 42]);
        // the payload starts past the local header's own name and extra fields; its sizes there may be zeroed by a
        // data descriptor, so the directory's are the ones honoured
        if (local + kLOCBytes > buf.size() || rd32(&buf[local]) != kLOCSig) {
            err = ze.name + ": no local file header where the directory says";
            return false;
        }
        const uint16_t lfn = rd16(&buf[local + 26]), lex = rd16(&buf[local + 28]);
        ze.data_off = (uint64_t) local + kLOCBytes + lfn + lex;
        entries.push_back(std::move(ze));
        p += kCENTBytes + (size_t) fnlen + exlen + cmlen;
    }

    // Q.npy: the (n_embd, rank) basis, little-endian float32, in either order
    const ZipEntry* q = find_entry(buf, entries, "Q.npy", err);
    if (q == nullptr) return false;
    if (q->method != 0) {
        err = "Q.npy: compressed .npz entries are not supported; save uncompressed with np.savez";
        return false;
    }
    std::string descr;
    NpyHeader qh;
    const uint8_t* qd = &buf[(size_t) q->data_off];
    if (!parse_npy(qd, (size_t) q->size, descr, qh, err)) {
        err = "Q.npy: " + err;
        return false;
    }
    if (descr != "<f4") {
        err = "Q.npy: dtype " + descr + ", expected little-endian float32 (<f4)";
        return false;
    }
    if (qh.shape.size() != 2) {
        err = "Q.npy: shape is not (n_embd, rank)";
        return false;
    }
    const int64_t q_rows = qh.shape[0], rank = qh.shape[1];
    if (q_rows != n_embd) {
        err = "Q.npy: shape (" + std::to_string(q_rows) + ", " + std::to_string(rank) + "), the model's n_embd is " +
              std::to_string(n_embd);
        return false;
    }
    if (rank < 1 || rank > kProjEditMaxRank) {
        err = "Q.npy: rank " + std::to_string(rank) + " is outside 1.." + std::to_string(kProjEditMaxRank);
        return false;
    }
    {
        const uint64_t want = (uint64_t) n_embd * (uint64_t) rank * 4;
        if (q->size - qh.total != want) {
            err = "Q.npy: " + std::to_string(q->size - qh.total) + " bytes of data, the shape asks for " +
                  std::to_string(want);
            return false;
        }
    }
    ProjEdit parsed;
    parsed.n_embd = n_embd;
    parsed.rank = (int) rank;
    parsed.basis.resize((size_t) rank * (size_t) n_embd);
    const uint8_t* qraw = qd + qh.total;   // the payload's bytes: read element by element, at any offset
    if (qh.fortran_order) {   // column-major: element (d, k) already sits at k * n_embd + d
        std::memcpy(parsed.basis.data(), qraw, (size_t) parsed.basis.size() * sizeof(float));
    } else {                  // row-major: element (d, k) sits at d * rank + k
        for (int64_t d = 0; d < n_embd; ++d)
            for (int64_t k = 0; k < rank; ++k)
                parsed.basis[(size_t) k * (size_t) n_embd + (size_t) d] =
                    npy_f32(qraw + ((size_t) d * (size_t) rank + (size_t) k) * 4);
    }

    // scales.npy: the (n_layers, 2) attention and shared-expert scales, in either order
    const ZipEntry* s = find_entry(buf, entries, "scales.npy", err);
    if (s == nullptr) return false;
    if (s->method != 0) {
        err = "scales.npy: compressed .npz entries are not supported; save uncompressed with np.savez";
        return false;
    }
    NpyHeader sh;
    const uint8_t* sd = &buf[(size_t) s->data_off];
    if (!parse_npy(sd, (size_t) s->size, descr, sh, err)) {
        err = "scales.npy: " + err;
        return false;
    }
    if (descr != "<f4") {
        err = "scales.npy: dtype " + descr + ", expected little-endian float32 (<f4)";
        return false;
    }
    if (sh.shape.size() != 2 || sh.shape[1] != 2) {
        err = "scales.npy: shape is not (n_layers, 2)";
        return false;
    }
    if (sh.shape[0] != n_layers) {
        err = "scales.npy: shape (" + std::to_string(sh.shape[0]) + ", 2), the model has " + std::to_string(n_layers) +
              " layers";
        return false;
    }
    parsed.n_layers = n_layers;
    parsed.attn_scales.assign((size_t) n_layers, 0.0f);
    parsed.shared_scales.assign((size_t) n_layers, 0.0f);
    {
        const uint64_t want = (uint64_t) n_layers * 2 * 4;
        if (s->size - sh.total != want) {
            err = "scales.npy: " + std::to_string(s->size - sh.total) + " bytes of data, the shape asks for " +
                  std::to_string(want);
            return false;
        }
        const uint8_t* sraw = sd + sh.total;   // the payload's bytes, at the offset the .npz gives it
        if (sh.fortran_order) {   // column-major: column j of layer l sits at j * n_layers + l
            for (int l = 0; l < n_layers; ++l) {
                parsed.attn_scales[(size_t) l] = npy_f32(sraw + (size_t) l * 4);
                parsed.shared_scales[(size_t) l] = npy_f32(sraw + ((size_t) n_layers + (size_t) l) * 4);
            }
        } else {                  // row-major: layer l's pair sits at 2 * l
            for (int l = 0; l < n_layers; ++l) {
                parsed.attn_scales[(size_t) l] = npy_f32(sraw + (size_t) l * 8);
                parsed.shared_scales[(size_t) l] = npy_f32(sraw + (size_t) l * 8 + 4);
            }
        }
    }

    // every value finite
    for (float v : parsed.basis)
        if (!std::isfinite(v)) {
            err = "Q.npy: the basis holds a value that is not finite";
            return false;
        }
    for (float v : parsed.attn_scales)
        if (!std::isfinite(v)) {
            err = "scales.npy: an attention scale is not finite";
            return false;
        }
    for (float v : parsed.shared_scales)
        if (!std::isfinite(v)) {
            err = "scales.npy: a shared-expert scale is not finite";
            return false;
        }
    out = std::move(parsed);
    return true;
}

void proj_edit_apply_cpu(float* y, const float* q_basis, int rows, int n_embd, int rank, float scale) {
    if (rows <= 0 || rank <= 0 || n_embd <= 0 || scale == 0.0f) return;
    std::vector<double> dot((size_t) rank);
    for (int t = 0; t < rows; ++t) {
        float* row = y + (size_t) t * (size_t) n_embd;
        std::fill(dot.begin(), dot.end(), 0.0);
        for (int k = 0; k < rank; ++k) {
            const float* b = q_basis + (size_t) k * (size_t) n_embd;
            double s = 0.0;
            for (int d = 0; d < n_embd; ++d) s += (double) row[d] * (double) b[d];
            dot[(size_t) k] = s;
        }
        for (int d = 0; d < n_embd; ++d) {
            double corr = 0.0;
            for (int k = 0; k < rank; ++k)
                corr += dot[(size_t) k] * (double) q_basis[(size_t) k * (size_t) n_embd + (size_t) d];
            row[d] -= (float) ((double) scale * corr);
        }
    }
}

}  // namespace basalt::models::deepseek41
