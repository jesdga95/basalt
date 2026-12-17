// src/models/deepseek41/proj_edit_test.cpp - the --proj-edit .npz reader and the edit's host math (no GPU): the
// synthetic files are built here byte by byte (a STORED ZIP of .npy arrays, both fortran_orders, a data descriptor,
// a v2.0 header), every refusal is checked, the host math against hand-calculated literals, and - where this machine
// has it - the real edit file against its known values.
#include "models/deepseek41/proj_edit.hpp"

#include "basalt/platform/file.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <string>
#include <vector>

using namespace basalt::models::deepseek41;

static int g_fail = 0;
#define CHECK(c)                                                                     \
    do {                                                                             \
        if (!(c)) {                                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);        \
            ++g_fail;                                                                \
        }                                                                            \
    } while (0)

namespace {

// ---- the synthetic .npz: little-endian writers for the .npy arrays and the STORED ZIP around them

void put16(std::vector<uint8_t>& v, uint16_t x) { v.push_back((uint8_t) (x & 0xff)); v.push_back((uint8_t) (x >> 8)); }
void put32(std::vector<uint8_t>& v, uint32_t x) {
    v.push_back((uint8_t) (x & 0xff));
    v.push_back((uint8_t) (x >> 8));
    v.push_back((uint8_t) (x >> 16));
    v.push_back((uint8_t) (x >> 24));
}
void put_f32(std::vector<uint8_t>& v, float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    put32(v, u);
}

uint32_t crc32(const uint8_t* d, size_t n) {
    static uint32_t table[256];
    static bool built = false;
    if (!built) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int j = 0; j < 8; ++j) c = (c >> 1) ^ (0xedb88320u & (uint32_t) (int32_t) -(c & 1));
            table[i] = c;
        }
        built = true;
    }
    uint32_t c = 0xffffffffu;
    for (size_t i = 0; i < n; ++i) c = (c >> 8) ^ table[(c ^ d[i]) & 0xff];
    return c ^ 0xffffffffu;
}

/// A .npy array (v1.0 or v2.0 header): little-endian float32, the dict's shape and fortran_order as given, the
/// header padded to 64 bytes as numpy writes it. `extra` appends bytes past the array's values (for the size
/// refusals).
std::vector<uint8_t> make_npy(const std::vector<float>& data, std::initializer_list<int64_t> shape, bool fortran,
                              const char* descr = "<f4", int version = 1, const std::vector<float>& extra = {}) {
    std::string dict = "{'descr': '";
    dict += descr;
    dict += "', 'fortran_order': ";
    dict += fortran ? "True" : "False";
    dict += ", 'shape': (";
    bool first = true;
    for (int64_t s : shape) {
        if (!first) dict += ", ";
        first = false;
        dict += std::to_string(s);
    }
    dict += "), }";
    size_t hlen = dict.size() + 1;   // the closing newline
    while ((10 + hlen) % 64 != 0) ++hlen;
    dict += std::string(hlen - dict.size() - 1, ' ');
    dict += "\n";
    std::vector<uint8_t> v;
    v.push_back(0x93);   // the .npy magic \x93NUMPY, byte by byte (an insert here trips GCC 13's
    v.push_back('N');    // -Wstringop-overflow on the vector's grown buffer)
    v.push_back('U');
    v.push_back('M');
    v.push_back('P');
    v.push_back('Y');
    v.push_back((uint8_t) version);
    v.push_back(0);
    if (version == 1)
        put16(v, (uint16_t) hlen);
    else
        put32(v, (uint32_t) hlen);
    v.insert(v.end(), dict.begin(), dict.end());
    for (float f : data) put_f32(v, f);
    for (float f : extra) put_f32(v, f);
    return v;
}

struct ZipPart {
    std::string name;
    std::vector<uint8_t> data;
    uint16_t method = 0;
    bool descriptor = false;   // the local header's sizes zeroed, a data descriptor after the data
};

/// An uncompressed (or, for one part, method 8) ZIP: local headers, the data, the central directory, the EOCD.
std::vector<uint8_t> make_zip(const std::vector<ZipPart>& parts) {
    std::vector<uint8_t> z;
    struct Rec {
        uint32_t crc, size, off;
    };
    std::vector<Rec> recs;
    for (const ZipPart& p : parts) {
        Rec r;
        r.crc = crc32(p.data.data(), p.data.size());
        r.size = (uint32_t) p.data.size();
        r.off = (uint32_t) z.size();
        put32(z, 0x04034b50u);            // PK\x03\x04
        put16(z, 20);                     // version needed
        put16(z, p.descriptor ? 8 : 0);   // flag: bit 3 when the sizes follow the data
        put16(z, p.method);
        put16(z, 0);                      // time
        put16(z, 0x2821);                 // date
        put32(z, r.crc);
        put32(z, p.descriptor ? 0 : r.size);
        put32(z, p.descriptor ? 0 : r.size);
        put16(z, (uint16_t) p.name.size());
        put16(z, 0);
        z.insert(z.end(), p.name.begin(), p.name.end());
        z.insert(z.end(), p.data.begin(), p.data.end());
        if (p.descriptor) {
            put32(z, 0x08074b50u);
            put32(z, r.crc);
            put32(z, r.size);
            put32(z, r.size);
        }
        recs.push_back(r);
    }
    const uint32_t cd_off = (uint32_t) z.size();
    for (size_t i = 0; i < parts.size(); ++i) {
        put32(z, 0x02014b50u);            // PK\x01\x02
        put16(z, 20);
        put16(z, 20);
        put16(z, parts[i].descriptor ? 8 : 0);
        put16(z, parts[i].method);
        put16(z, 0);
        put16(z, 0x2821);
        put32(z, recs[i].crc);
        put32(z, recs[i].size);
        put32(z, recs[i].size);
        put16(z, (uint16_t) parts[i].name.size());
        put16(z, 0);
        put16(z, 0);
        put16(z, 0);
        put16(z, 0);
        put32(z, 0);
        put32(z, recs[i].off);
        z.insert(z.end(), parts[i].name.begin(), parts[i].name.end());
    }
    const uint32_t cd_size = (uint32_t) z.size() - cd_off;
    put32(z, 0x06054b50u);                // PK\x05\x06
    put16(z, 0);
    put16(z, 0);
    put16(z, (uint16_t) parts.size());
    put16(z, (uint16_t) parts.size());
    put32(z, cd_size);
    put32(z, cd_off);
    put16(z, 0);
    return z;
}

bool write_file(const std::string& path, const std::vector<uint8_t>& v) {
    std::FILE* f = basalt::platform::open_file_utf8(path, "wb");
    if (f == nullptr) return false;
    const bool ok = v.empty() || std::fwrite(v.data(), 1, v.size(), f) == v.size();
    std::fclose(f);
    return ok;
}

int g_tmp = 0;
std::string tmp_path() {
    return basalt::platform::temp_dir() + "/basalt_proj_edit_test_" + std::to_string(g_tmp++) + ".npz";
}

/// Q (row-major logical values d x k) and S (layers x 2) as .npy bytes in the given orders.
std::vector<uint8_t> edit_npz(const std::vector<float>& q_raw, std::initializer_list<int64_t> q_shape, bool q_f,
                              const std::vector<float>& s_raw, std::initializer_list<int64_t> s_shape, bool s_f) {
    return make_zip({{"Q.npy", make_npy(q_raw, q_shape, q_f)}, {"scales.npy", make_npy(s_raw, s_shape, s_f)}});
}

}  // namespace

int main() {
    // ---- the host math against hand-calculated literals
    {
        // one row, rank 1, basis [1, 2, 3]: dot = 1*1 + 0*2 + (-1)*3 = -2; y -= 1 * (-2) * basis
        // -> [1 + 2, 0 + 4, -1 + 6] = [3, 4, 5]
        float y[3] = {1.0f, 0.0f, -1.0f};
        const float basis[3] = {1.0f, 2.0f, 3.0f};
        proj_edit_apply_cpu(y, basis, 1, 3, 1, 1.0f);
        CHECK(y[0] == 3.0f && y[1] == 4.0f && y[2] == 5.0f);

        // two rows stay independent: each row's dot comes from its own values before the edit
        // basis [1, 1], scale 1: row [1, 2] -> dot 3 -> [-2, -1]; row [3, 4] -> dot 7 -> [-4, -3]
        float y2[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        const float basis2[2] = {1.0f, 1.0f};
        proj_edit_apply_cpu(y2, basis2, 2, 2, 1, 1.0f);
        CHECK(y2[0] == -2.0f && y2[1] == -1.0f && y2[2] == -4.0f && y2[3] == -3.0f);

        // rank 2, the identity basis, scale 2: [3, 4] -> dot (3, 4) -> [3 - 6, 4 - 8] = [-3, -4]
        float y3[2] = {3.0f, 4.0f};
        const float basis3[4] = {1.0f, 0.0f, 0.0f, 1.0f};
        proj_edit_apply_cpu(y3, basis3, 1, 2, 2, 2.0f);
        CHECK(y3[0] == -3.0f && y3[1] == -4.0f);

        // a 0 scale and no rows are no-ops, bit for bit
        float y4[3] = {1.5f, -2.25f, 0.0f};
        const float keep[3] = {1.5f, -2.25f, 0.0f};
        proj_edit_apply_cpu(y4, basis, 1, 3, 1, 0.0f);
        CHECK(std::memcmp(y4, keep, sizeof keep) == 0);
        proj_edit_apply_cpu(y4, basis, 0, 3, 1, 1.0f);
        CHECK(std::memcmp(y4, keep, sizeof keep) == 0);
    }

    // ---- the reader: both fortran_orders, rank 1 and 2, hand-checkable values
    {
        // Q (logical, d x k) = [[1, 2], [3, 4], [5, 6], [7, 8]] over n_embd 4, rank 2; the basis is
        // [Q(0,0), Q(1,0), Q(2,0), Q(3,0), Q(0,1), Q(1,1), Q(2,1), Q(3,1)] = [1, 3, 5, 7, 2, 4, 6, 8] whatever the
        // file's order. S (layers x 2) = [[10, 20], [30, 40], [50, 60]] over 3 layers: attn [10, 30, 50],
        // shared [20, 40, 60].
        const std::vector<float> q_f_true = {1, 3, 5, 7, 2, 4, 6, 8};   // column-major holds the same values
        const std::vector<float> q_f_false = {1, 2, 3, 4, 5, 6, 7, 8};  // row-major: (d, k) at d * 2 + k
        const std::vector<float> s_f_true = {10, 30, 50, 20, 40, 60};
        const std::vector<float> s_f_false = {10, 20, 30, 40, 50, 60};
        const std::vector<float> want_basis = {1, 3, 5, 7, 2, 4, 6, 8};
        const float want_attn[3] = {10, 30, 50}, want_shared[3] = {20, 40, 60};
        const bool orders[4][2] = {{true, true}, {false, false}, {true, false}, {false, true}};
        for (const bool* o : orders) {
            const std::string path = tmp_path();
            CHECK(write_file(path, edit_npz(o[0] ? q_f_true : q_f_false, {4, 2}, o[0],
                                            o[1] ? s_f_true : s_f_false, {3, 2}, o[1])));
            ProjEdit pe;
            std::string err;
            const bool ok = load_proj_edit(path, 4, 3, pe, err);
            CHECK(ok);
            if (ok) {
                CHECK(pe.active() && pe.rank == 2 && pe.n_embd == 4 && pe.n_layers == 3);
                CHECK(pe.basis == want_basis);
                CHECK(pe.attn_scales.size() == 3 && std::memcmp(pe.attn_scales.data(), want_attn, sizeof want_attn) == 0);
                CHECK(pe.shared_scales.size() == 3 &&
                      std::memcmp(pe.shared_scales.data(), want_shared, sizeof want_shared) == 0);
                CHECK(pe.active_attn_layers() == 3 && pe.active_shared_layers() == 3);
                CHECK(pe.attn_scale(1) == 30.0f && pe.shared_scale(2) == 60.0f);
            } else {
                std::fprintf(stderr, "  %s\n", err.c_str());
            }
            std::remove(path.c_str());
        }
        // rank 1
        {
            const std::string path = tmp_path();
            CHECK(write_file(path, edit_npz({5, 6, 7, 8}, {4, 1}, false, {9, 0, 8, 0, 7, 0}, {3, 2}, false)));
            ProjEdit pe;
            std::string err;
            CHECK(load_proj_edit(path, 4, 3, pe, err));
            CHECK(pe.rank == 1);
            CHECK(pe.basis.size() == 4 && pe.basis[0] == 5.0f && pe.basis[3] == 8.0f);
            CHECK(pe.shared_scale(0) == 0.0f && pe.active_shared_layers() == 0);
            std::remove(path.c_str());
        }
        // a v2.0 header (a 32-bit header length) reads the same
        {
            const std::string path = tmp_path();
            CHECK(write_file(path, make_zip({{"Q.npy", make_npy(q_f_false, {4, 2}, false, "<f4", 2)},
                                             {"scales.npy", make_npy(s_f_false, {3, 2}, false, "<f4", 2)}})));
            ProjEdit pe;
            std::string err;
            CHECK(load_proj_edit(path, 4, 3, pe, err));
            CHECK(pe.basis == want_basis);
            std::remove(path.c_str());
        }
        // a data-descriptor entry (flag bit 3, the local sizes zeroed) reads from the directory's sizes
        {
            const std::string path = tmp_path();
            CHECK(write_file(path, make_zip({{.name = "Q.npy", .data = make_npy(q_f_false, {4, 2}, false), .descriptor = true},
                                             {.name = "scales.npy", .data = make_npy(s_f_false, {3, 2}, false), .descriptor = true}})));
            ProjEdit pe;
            std::string err;
            CHECK(load_proj_edit(path, 4, 3, pe, err));
            CHECK(pe.basis == want_basis);
            std::remove(path.c_str());
        }
    }

    // ---- the refusals
    {
        ProjEdit pe;
        std::string err;
        auto refused = [&](const std::string& path, const char* what) {
            err.clear();
            CHECK(!load_proj_edit(path, 4, 3, pe, err));
            CHECK(!pe.active());
            if (err.empty()) std::fprintf(stderr, "FAIL: %s gave no error\n", what);
        };
        // a missing file
        refused("/no/such/file/at/all.npz", "missing file");
        // not a ZIP at all, and too small to be one
        {
            const std::string path = tmp_path();
            const std::vector<uint8_t> junk = {'n', 'o', 't', ' ', 'a', ' ', 'z', 'i', 'p'};
            CHECK(write_file(path, junk));
            refused(path, "bad ZIP");
            std::remove(path.c_str());
            const std::string empty = tmp_path();
            CHECK(write_file(empty, {}));
            refused(empty, "empty file");
            std::remove(empty.c_str());
        }
        // a compressed entry (method 8)
        {
            const std::string path = tmp_path();
            CHECK(write_file(path, make_zip({{.name = "Q.npy", .data = make_npy({1, 2, 3, 4}, {4, 2}, false), .method = 8},
                                             {.name = "scales.npy", .data = make_npy({1, 0, 2, 0}, {3, 2}, false)}})));
            err.clear();
            CHECK(!load_proj_edit(path, 4, 3, pe, err));
            CHECK(err.find("compressed .npz entries are not supported; save uncompressed with np.savez") !=
                  std::string::npos);
            std::remove(path.c_str());
        }
        // a missing entry
        {
            const std::string path = tmp_path();
            CHECK(write_file(path, make_zip({{"Q.npy", make_npy({1, 2, 3, 4}, {4, 2}, false)}})));
            refused(path, "missing scales.npy");
            std::remove(path.c_str());
        }
        // wrong shapes: Q's rows against n_embd, Q's rank against 1..16, scales' layers and columns. Each entry is
        // shape-checked before its payload's size, so the values never matter; Q carries 8 floats for shape (4, 2)
        // so the two scales cases reach the scales check with Q itself accepted.
        {
            struct Case {
                std::initializer_list<int64_t> q_shape;
                std::initializer_list<int64_t> s_shape;
                const char* what;
            };
            const Case cases[] = {
                {{5, 2}, {3, 2}, "Q rows != n_embd"},
                {{4, 0}, {3, 2}, "rank 0"},
                {{4, 17}, {3, 2}, "rank 17"},
                {{4, 2}, {4, 2}, "scales layers != n_layers"},
                {{4, 2}, {3, 3}, "scales columns != 2"},
                {{4}, {3, 2}, "Q not 2-D"},
            };
            for (const Case& c : cases) {
                const std::string path = tmp_path();
                CHECK(write_file(path, edit_npz(std::vector<float>(8, 0.0f), c.q_shape, false,
                                                std::vector<float>(6, 0.0f), c.s_shape, false)));
                refused(path, c.what);
                std::remove(path.c_str());
            }
        }
        // wrong dtype: big-endian float32 and float64 are both refused
        {
            for (const char* descr : {">f4", "<f8"}) {
                const std::string path = tmp_path();
                CHECK(write_file(path, make_zip({{"Q.npy", make_npy({}, {4, 2}, false, descr)},
                                                 {"scales.npy", make_npy({}, {3, 2}, false)}})));
                err.clear();
                CHECK(!load_proj_edit(path, 4, 3, pe, err));
                CHECK(err.find("dtype") != std::string::npos);
                std::remove(path.c_str());
            }
        }
        // NaN and Inf in the basis and the scales
        {
            const float nan = std::nanf(""), inf = std::numeric_limits<float>::infinity();
            const std::string path = tmp_path();
            CHECK(write_file(path, edit_npz(std::vector<float>{1, nan, 3, 4, 5, 6, 7, 8}, {4, 2}, false,
                                            std::vector<float>(6, 0.0f), {3, 2}, false)));
            refused(path, "NaN basis");
            std::remove(path.c_str());
            CHECK(write_file(path, edit_npz(std::vector<float>(8, 1.0f), {4, 2}, false,
                                            std::vector<float>{10, 20, 30, inf, 50, 60}, {3, 2}, false)));
            refused(path, "Inf scales");
            std::remove(path.c_str());
        }
        // a payload that is not exactly the shape's bytes
        {
            const std::string path = tmp_path();
            CHECK(write_file(path, make_zip({{"Q.npy", make_npy(std::vector<float>(8, 1.0f), {4, 2}, false, "<f4", 1,
                                                               std::vector<float>(4, 2.0f))},
                                             {"scales.npy", make_npy(std::vector<float>(6, 1.0f), {3, 2}, false)}})));
            err.clear();
            CHECK(!load_proj_edit(path, 4, 3, pe, err));
            CHECK(err.find("bytes of data") != std::string::npos);
            std::remove(path.c_str());
        }
        // a truncated body: the directory's size runs past the file
        {
            std::vector<uint8_t> z = edit_npz(std::vector<float>(8, 1.0f), {4, 2}, false, std::vector<float>(6, 1.0f),
                                              {3, 2}, false);
            const size_t eocd = z.size() - 22;
            CHECK(eocd >= 22);
            const uint32_t cd_off = z[eocd + 16] | ((uint32_t) z[eocd + 17] << 8) | ((uint32_t) z[eocd + 18] << 16) |
                                    ((uint32_t) z[eocd + 19] << 24);
            CHECK(cd_off + 46 <= z.size());
            // the first entry claims the file's whole size from its data's start, so its bytes run past the file
            const uint32_t bigger = (uint32_t) z.size();
            for (size_t off : {size_t{20}, size_t{24}}) {
                z[cd_off + off] = (uint8_t) bigger;
                z[cd_off + off + 1] = (uint8_t) (bigger >> 8);
                z[cd_off + off + 2] = (uint8_t) (bigger >> 16);
                z[cd_off + off + 3] = (uint8_t) (bigger >> 24);
            }
            const std::string path = tmp_path();
            CHECK(write_file(path, z));
            err.clear();
            CHECK(!load_proj_edit(path, 4, 3, pe, err));
            CHECK(err.find("truncated") != std::string::npos);
            std::remove(path.c_str());
        }
    }

    // ---- the real edit file, when this machine has it
    {
        const std::string real = "/tmp/abliteration-edit.npz";
        uint64_t bytes = 0;
        if (basalt::platform::file_size(real, bytes) && bytes > 0) {
            ProjEdit pe;
            std::string err;
            CHECK(load_proj_edit(real, 5120, 40, pe, err));
            CHECK(pe.rank == 2 && pe.n_embd == 5120 && pe.n_layers == 40);
            CHECK(pe.active_attn_layers() == 32 && pe.active_shared_layers() == 30);
            CHECK(std::fabs(pe.basis[0] - (-0.014029471f)) < 1e-6f);
            CHECK(std::fabs(pe.basis[5120] - 0.021323059f) < 1e-6f);
            CHECK(std::fabs(pe.attn_scales[0] - 0.520094335f) < 1e-6f);
            CHECK(std::fabs(pe.attn_scales[16] - 1.928854227f) < 1e-6f);
            CHECK(std::fabs(pe.shared_scales[16] - 0.796624660f) < 1e-6f);
            CHECK(std::fabs(pe.shared_scales[39] - 0.174787670f) < 1e-6f);
            CHECK(pe.attn_scales[39] == 0.0f && pe.shared_scales[0] == 0.0f);
            // the basis is orthonormal: Q^T Q is the identity
            for (int k1 = 0; k1 < pe.rank; ++k1)
                for (int k2 = 0; k2 < pe.rank; ++k2) {
                    double s = 0.0;
                    for (int d = 0; d < pe.n_embd; ++d)
                        s += (double) pe.basis[(size_t) k1 * (size_t) pe.n_embd + (size_t) d] *
                             (double) pe.basis[(size_t) k2 * (size_t) pe.n_embd + (size_t) d];
                    CHECK(std::fabs(s - (k1 == k2 ? 1.0 : 0.0)) < 1e-5);
                }
            // the host math on one real row stays finite and moves it by the edit's size
            std::vector<float> y((size_t) pe.n_embd, 0.01f);
            const std::vector<float> before = y;
            proj_edit_apply_cpu(y.data(), pe.basis.data(), 1, pe.n_embd, pe.rank, pe.attn_scale(0));
            bool moved = false;
            for (size_t i = 0; i < y.size(); ++i) {
                CHECK(std::isfinite(y[i]));
                moved = moved || y[i] != before[i];
            }
            CHECK(moved);
        } else {
            std::printf("real-file check skipped (no %s)\n", real.c_str());
        }
    }

    std::printf(g_fail ? "FAILED (%d)\n" : "PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
