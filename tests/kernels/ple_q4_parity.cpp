// A small synthetic Q4_1 / Q4_0 PLE table through PleTable: every element against an independent decode.
// Q4_1 is asymmetric (value = code * d + m with code 0..15) and Q4_0 is symmetric (value = (code - 8) * d).
// Single reads, the batched issue/collect path and the Direct reader all read the same bits of a one-tensor
// GGUF, whose first rows carry hand-picked patterns and whose later rows are random.
#include "basalt/models/qwen4exp/kernels/ngram.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

namespace k = basalt::kernels;

constexpr uint32_t kTypeQ4_0 = 2;
constexpr uint32_t kTypeQ4_1 = 3;
constexpr uint32_t kRows = 4096;

template <typename T>
void put(std::vector<uint8_t>& b, T v) {
    const auto* p = (const uint8_t*) &v;
    b.insert(b.end(), p, p + sizeof(T));
}

float half_value(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float sign = (h & 0x8000) ? -1.0f : 1.0f;
    return e == 0 ? sign * std::ldexp((float) m, -24) : sign * std::ldexp((float) (m + 1024), e - 25);
}

struct RowSpec {
    std::vector<uint16_t> d;
    std::vector<uint16_t> m;
    std::vector<int> code;
};

RowSpec row_spec(uint32_t row, int hd) {
    const int blocks = hd / 32;
    RowSpec s{std::vector<uint16_t>(blocks), std::vector<uint16_t>(blocks), std::vector<int>(hd)};
    const uint16_t one = 0x3C00, neg1 = 0xBC00, half = 0x3800;
    auto fill_dm = [&](uint16_t d, uint16_t m) {
        for (int b = 0; b < blocks; ++b) {
            s.d[b] = d;
            s.m[b] = m;
        }
    };
    switch (row) {
    case 0: fill_dm(one, 0x0000); for (int i = 0; i < hd; ++i) s.code[i] = 0; break;
    case 1: fill_dm(one, 0x0000); for (int i = 0; i < hd; ++i) s.code[i] = 15; break;
    case 2: fill_dm(one, 0x0000); for (int i = 0; i < hd; ++i) s.code[i] = i & 15; break;
    case 3: fill_dm(one, one); for (int i = 0; i < hd; ++i) s.code[i] = 0; break;
    case 4: fill_dm(one, neg1); for (int i = 0; i < hd; ++i) s.code[i] = 15; break;
    case 5: fill_dm(neg1, 0x0000); for (int i = 0; i < hd; ++i) s.code[i] = 0; break;
    case 6: fill_dm(neg1, neg1); for (int i = 0; i < hd; ++i) s.code[i] = (i & 1) ? 15 : 0; break;
    case 7: fill_dm(0x0400, 0x0000); for (int i = 0; i < hd; ++i) s.code[i] = 15; break;
    case 8: fill_dm(0x2400, 0x2400); for (int i = 0; i < hd; ++i) s.code[i] = (i * 7) & 15; break;
    case 9: fill_dm(one, 0x8000); for (int i = 0; i < hd; ++i) s.code[i] = i % 16; break;
    case 10: fill_dm(0x0000, one); for (int i = 0; i < hd; ++i) s.code[i] = 15; break;
    case 11: fill_dm(0x0000, 0x0000); for (int i = 0; i < hd; ++i) s.code[i] = i & 15; break;
    case 12: fill_dm(one, 0x0000); for (int i = 0; i < hd; ++i) s.code[i] = 8 + (i & 7); break;
    case 13: fill_dm(one, 0x0000); for (int i = 0; i < hd; ++i) s.code[i] = (i % 32) < 16 ? 15 : 0; break;
    case 14: fill_dm(0x7BFF, 0xC800); for (int i = 0; i < hd; ++i) s.code[i] = 15; break;
    case 15: fill_dm(0x0400, half); for (int i = 0; i < hd; ++i) s.code[i] = (i & 1) ? 0 : 15; break;
    default: {
        std::mt19937 rng(row * 2654435761u + 11u);
        for (int b = 0; b < blocks; ++b) {
            s.d[b] = (uint16_t) (0x2000 + rng() % 0x2000);
            s.m[b] = (uint16_t) (0x2000 + rng() % 0x2000);
            if (rng() & 1) s.d[b] |= 0x8000;
            if (rng() & 3) s.m[b] |= 0x8000;
        }
        for (int i = 0; i < hd; ++i) s.code[i] = (int) (rng() & 15);
        break;
    }
    }
    return s;
}

void put_row(std::vector<uint8_t>& b, const RowSpec& s, int hd, bool q4_1) {
    const int blocks = hd / 32;
    for (int blk = 0; blk < blocks; ++blk) {
        put<uint16_t>(b, s.d[blk]);
        if (q4_1) put<uint16_t>(b, s.m[blk]);
        for (int j = 0; j < 16; ++j) {
            const uint8_t lo = (uint8_t) (s.code[blk * 32 + j] & 15);
            const uint8_t hi = (uint8_t) (s.code[blk * 32 + j + 16] & 15);
            put<uint8_t>(b, (uint8_t) (lo | (hi << 4)));
        }
    }
}

float want_value(const RowSpec& s, int i, bool q4_1) {
    const float d = half_value(s.d[i / 32]);
    return q4_1 ? (float) s.code[i] * d + half_value(s.m[i / 32])
                : (float) (s.code[i] - 8) * d;
}

bool write_gguf(const std::string& path, const std::vector<RowSpec>& specs, int hd, uint32_t type_id, bool q4_1) {
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u);   // "GGUF"
    put<uint32_t>(b, 3);
    put<uint64_t>(b, 1);
    put<uint64_t>(b, 0);
    const std::string name = "per_layer_token_embd.weight";
    put<uint64_t>(b, name.size());
    b.insert(b.end(), name.begin(), name.end());
    put<uint32_t>(b, 2);
    put<uint64_t>(b, (uint64_t) hd);
    put<uint64_t>(b, kRows);
    put<uint32_t>(b, type_id);
    put<uint64_t>(b, 0);
    b.resize((b.size() + 31) / 32 * 32);
    for (uint32_t r = 0; r < kRows; ++r) put_row(b, specs[r], hd, q4_1);
    std::ofstream out(path, std::ios::binary);
    out.write((const char*) b.data(), (std::streamsize) b.size());
    return out.good();
}

bool same(float got, float want) {
    if (std::isnan(want) || std::isnan(got)) return std::isnan(want) && std::isnan(got);
    return std::fabs((double) got - (double) want) <= 1e-6 * (std::fabs((double) want) + 1e-30);
}

void check_rows(const k::PleTable& table, const char* what, const std::vector<uint32_t>& rows,
                const std::vector<RowSpec>& specs, int hd, bool q4_1, long long& checked, int& bad) {
    std::vector<float> got(hd);
    for (uint32_t r : rows) {
        table.read_row(r, got.data());
        for (int i = 0; i < hd; ++i) {
            ++checked;
            const float want = want_value(specs[r], i, q4_1);
            if (!same(got[i], want)) {
                if (bad < 8)
                    std::fprintf(stderr, "%s row %u element %d: got %g, want %g\n", what, r, i,
                                 (double) got[i], (double) want);
                ++bad;
            }
        }
    }
}

int run_case(const char* fmt_name, uint32_t type_id, bool q4_1, int hd) {
    const std::string path = (std::filesystem::temp_directory_path() /
                              (std::string("ple_") + fmt_name + "_" + std::to_string(hd) + "_parity.gguf")).string();
    std::vector<RowSpec> specs(kRows);
    for (uint32_t r = 0; r < kRows; ++r) specs[r] = row_spec(r, hd);
    if (!write_gguf(path, specs, hd, type_id, q4_1)) {
        std::fprintf(stderr, "cannot write %s\n", path.c_str());
        return 2;
    }
    long long checked = 0;
    int bad = 0;

    std::vector<uint32_t> probes;
    for (uint32_t r = 0; r < 16; ++r) probes.push_back(r);
    probes.push_back(kRows - 1);
    std::mt19937 rng(7);
    for (int i = 0; i < 64; ++i) probes.push_back(rng() % kRows);

    std::string err;
    k::PleTable table;
    k::PleIoOptions mo;
    mo.mode = k::PleIo::Mmap;
    if (!table.open(path, err, mo)) {
        std::fprintf(stderr, "open: %s\n", err.c_str());
        return 1;
    }
    if (std::strcmp(table.format(), fmt_name) != 0 || table.rows() != kRows || table.head_dim() != hd) {
        std::fprintf(stderr, "open gave %s x %llu (hd=%d), expected %s x %u (hd=%d)\n", table.format(),
                     (unsigned long long) table.rows(), table.head_dim(), fmt_name, kRows, hd);
        return 1;
    }
    check_rows(table, "mapped", probes, specs, hd, q4_1, checked, bad);

    uint32_t batch[k::PLE_N_HEADS];
    for (int h = 0; h < k::PLE_N_HEADS; ++h) batch[h] = probes[(h * 5) % probes.size()];
    std::vector<float> out(k::PLE_N_HEADS * hd);
    if (!table.issue(batch) || !table.collect(out.data(), err)) {
        std::fprintf(stderr, "issue/collect: %s\n", err.c_str());
        return 1;
    }
    for (int h = 0; h < k::PLE_N_HEADS; ++h)
        for (int i = 0; i < hd; ++i) {
            ++checked;
            if (!same(out[h * hd + i], want_value(specs[batch[h]], i, q4_1))) {
                if (bad < 8) std::fprintf(stderr, "batch row %u element %d differs\n", batch[h], i);
                ++bad;
            }
        }
    table.close();

    k::PleTable direct;
    k::PleIoOptions dopt;
    dopt.mode = k::PleIo::Direct;
    dopt.cache_rows = 1u << 16;
    if (!direct.open(path, err, dopt)) {
        std::fprintf(stderr, "direct open: %s\n", err.c_str());
        return 1;
    }
    check_rows(direct, "direct", probes, specs, hd, q4_1, checked, bad);
    direct.close();

    std::filesystem::remove(path);
    std::printf("%s (hd=%d) PLE parity: %u-row synthetic table, %lld elements checked, %s\n", fmt_name, hd, kRows,
                checked, bad ? "FAILED" : "OK");
    return bad ? 1 : 0;
}

}  // namespace

int main() {
    if (run_case("Q4_1", kTypeQ4_1, true, k::PLE_HEAD_DIM) != 0) return 1;
    if (run_case("Q4_1", kTypeQ4_1, true, 128) != 0) return 1;
    if (run_case("Q4_0", kTypeQ4_0, false, k::PLE_HEAD_DIM) != 0) return 1;
    if (run_case("Q4_0", kTypeQ4_0, false, 128) != 0) return 1;
    return 0;
}
