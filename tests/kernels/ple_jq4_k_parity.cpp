// A synthetic JQ4_K PLE table through PleTable: single reads, the batched issue/collect path and the Direct
// reader, every element against ggml's reference dequantizer and a hand decode of the superblock's own fields.
// JQ4_K rows are halves of 256-value superblocks (144 bytes), so the reader's rows are superblocks: the
// fixture quantizes row pairs with ggml's JQ4_K reference quantizer, and the table's logical row count is
// twice the superblock count.  Hand-built pattern rows (zeros, large, denormal-scale, mixed) come first.
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/ggml/ggml.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

namespace k = basalt::kernels;

constexpr uint32_t kTypeJq4K = 47;   // the ggml type id this reader names "JQ4_K"
constexpr uint32_t kRows = 4096;     // logical rows: 2048 superblocks of 144 bytes
constexpr int kHd = 128;             // Qwen4's table width: 256 / 128 = 2 rows per superblock
constexpr int kSbPerRow = kHd / 16;  // sub-blocks of one row

template <typename T>
void put(std::vector<uint8_t>& b, T v) {
    const auto* p = (const uint8_t*) &v;
    b.insert(b.end(), p, p + sizeof(T));
}

// One row's values: the first 16 rows are hand-built patterns, the rest random.
void row_values(uint32_t row, float* out) {
    std::mt19937 rng(row * 2654435761u + 11u);
    std::normal_distribution<float> nd(0.f, 0.5f);
    switch (row % 16) {
    case 0: for (int i = 0; i < kHd; ++i) out[i] = 0.0f; break;
    case 1: for (int i = 0; i < kHd; ++i) out[i] = 1.0f; break;
    case 2: for (int i = 0; i < kHd; ++i) out[i] = -1.0f; break;
    case 3: for (int i = 0; i < kHd; ++i) out[i] = (i % 2 ? 1e4f : -1e4f); break;
    case 4: for (int i = 0; i < kHd; ++i) out[i] = (i % 2 ? 6e-5f : -6e-5f); break;
    case 5: for (int i = 0; i < kHd; ++i) out[i] = 100.f * nd(rng); break;
    default:
        for (int i = 0; i < kHd; ++i) out[i] = nd(rng);
        if (row < 16) for (int i = 0; i < kHd; ++i) out[i] = (i % 3 == 0 ? -1.f : i % 3 == 1 ? 0.25f : 3.f);
        break;
    }
}

bool write_gguf(const std::string& path) {
    const auto* qt = ggml_get_type_traits(GGML_TYPE_JQ4_K);
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u);   // "GGUF"
    put<uint32_t>(b, 3);
    put<uint64_t>(b, 1);             // tensors
    put<uint64_t>(b, 0);             // metadata
    const std::string name = "per_layer_token_embd.weight";
    put<uint64_t>(b, name.size());
    b.insert(b.end(), name.begin(), name.end());
    put<uint32_t>(b, 2);
    put<uint64_t>(b, kHd);
    put<uint64_t>(b, kRows);
    put<uint32_t>(b, kTypeJq4K);     // type
    put<uint64_t>(b, 0);             // offset within the data section
    b.resize((b.size() + 31) / 32 * 32);
    std::vector<float> x(2 * kHd);
    std::vector<uint8_t> blk(144);
    for (uint32_t sb = 0; sb < kRows / 2; ++sb) {
        row_values(2 * sb, x.data());
        row_values(2 * sb + 1, x.data() + kHd);
        qt->from_float_ref(x.data(), blk.data(), 2 * kHd);
        b.insert(b.end(), blk.begin(), blk.end());
    }
    std::ofstream out(path, std::ios::binary);
    out.write((const char*) b.data(), (std::streamsize) b.size());
    return out.good();
}

float h_f32(uint16_t u) {   // fp16 -> f32 by hand: sign, exponent, mantissa
    const int e = (u >> 10) & 0x1F, m = u & 0x3FF;
    const float sign = (u & 0x8000) ? -1.0f : 1.0f;
    if (e == 31) return m ? std::numeric_limits<float>::quiet_NaN() : sign * std::numeric_limits<float>::infinity();
    return e == 0 ? sign * std::ldexp((float) m, -24) : sign * std::ldexp((float) (m + 1024), e - 25);
}

const int kHandCode[16] = {-127, -96, -78, -62, -47, -34, -22, -11, -1, 11, 23, 36, 51, 67, 85, 104};

// One half row of one superblock, every field read out by hand.
void hand_row(const uint8_t* sb, int half, float* out) {
    const float d = h_f32((uint16_t) ((uint16_t) sb[0] | ((uint16_t) sb[1] << 8)));
    const int extra = sb[2] | (sb[3] << 8);
    for (int s = 0; s < kSbPerRow; ++s) {
        const int sub = half * kSbPerRow + s;
        const int lo = (sb[8 + sub / 2] >> (4 * (sub % 2))) & 0xf;
        const int hi = (sb[4 + sub / 4] >> (2 * (sub % 4))) & 3;
        const int ls = (lo | (hi << 4)) - 32;
        const int ph = ((extra >> sub) & 1) ? 15 : 0;
        const uint8_t* qs = sb + 16 + 16 * (sub / 2);
        for (int j = 0; j < 16; ++j) {
            const int code = (qs[j] >> (4 * (sub % 2))) & 0xf;
            out[s * 16 + j] = (d * (float) ls) * (float) (kHandCode[code] + ph);
        }
    }
}

// ggml's reference dequantizer over the whole superblock, then this row's half.
void ref_row(const uint8_t* sb, int half, float* out) {
    float want[2 * kHd];
    ggml_get_type_traits(GGML_TYPE_JQ4_K)->to_float(sb, want, 2 * kHd);
    std::memcpy(out, want + half * kHd, kHd * sizeof(float));
}

int check(k::PleTable& table, const std::vector<uint8_t>& blocks, const char* label, const std::vector<uint32_t>& probes,
          long long& checked, int& bad) {
    std::string err;
    std::vector<float> got(kHd), want(kHd), hand(kHd);
    for (uint32_t r : probes) {
        table.read_row(r, got.data());
        const uint32_t sb = r / 2, half = (int) (r % 2);
        if (r >= kRows) {
            for (int i = 0; i < kHd; ++i)
                if (got[i] != 0.0f) { std::printf("  %s row %u: out-of-range is %g\n", label, r, got[i]); ++bad; }
            checked += kHd;
            continue;
        }
        ref_row(blocks.data() + (size_t) sb * 144, half, want.data());
        hand_row(blocks.data() + (size_t) sb * 144, half, hand.data());
        for (int i = 0; i < kHd; ++i) {
            if (got[i] != want[i]) {
                std::printf("  %s row %u [%d]: %g vs ggml %g\n", label, r, i, got[i], want[i]);
                ++bad;
                break;
            }
            if (got[i] != hand[i]) {
                std::printf("  %s row %u [%d]: %g vs hand %g\n", label, r, i, got[i], hand[i]);
                ++bad;
                break;
            }
        }
        checked += kHd;
    }
    // the batched issue/collect path over the same probes
    uint32_t rows[16];
    for (int i = 0; i < 16; ++i) rows[i] = probes[i % probes.size()];
    float batch[16 * kHd];
    if (!table.issue(rows) || !table.collect(batch, err)) {
        std::printf("  %s collect: %s\n", label, err.c_str());
        ++bad;
        return bad;
    }
    for (int h = 0; h < 16; ++h) {
        const uint32_t r = rows[h], sb = r / 2;
        const int half = (int) (r % 2);
        if (r >= kRows) {
            for (int i = 0; i < kHd; ++i)
                if (batch[h * kHd + i] != 0.0f) { std::printf("  %s batch row %u: out-of-range is %g\n", label, r, batch[h * kHd + i]); ++bad; }
            continue;
        }
        ref_row(blocks.data() + (size_t) sb * 144, half, want.data());
        for (int i = 0; i < kHd; ++i)
            if (batch[h * kHd + i] != want[i]) {
                std::printf("  %s batch row %u [%d]: %g vs ggml %g\n", label, r, i, batch[h * kHd + i], want[i]);
                ++bad;
                break;
            }
        checked += kHd;
    }
    return bad;
}

}  // namespace

int main() {
    const std::string path = (std::filesystem::temp_directory_path() / "ple_jq4_k_parity.gguf").string();
    if (!write_gguf(path)) {
        std::fprintf(stderr, "cannot write %s\n", path.c_str());
        return 2;
    }
    // the fixture's own blocks, for the oracles
    const auto* qt = ggml_get_type_traits(GGML_TYPE_JQ4_K);
    std::vector<uint8_t> blocks((size_t) (kRows / 2) * 144);
    std::vector<float> x(2 * kHd);
    for (uint32_t sb = 0; sb < kRows / 2; ++sb) {
        row_values(2 * sb, x.data());
        row_values(2 * sb + 1, x.data() + kHd);
        qt->from_float_ref(x.data(), blocks.data() + (size_t) sb * 144, 2 * kHd);
    }

    std::vector<uint32_t> probes;
    for (uint32_t r = 0; r < 16; ++r) probes.push_back(r);   // every hand-built pattern row
    probes.push_back(kRows - 2);
    probes.push_back(kRows - 1);
    probes.push_back(kRows);          // out of range: zeros
    std::mt19937 rng(7);
    for (int i = 0; i < 64; ++i) probes.push_back(rng() % (kRows + 1));

    long long checked = 0;
    int bad = 0;
    std::string err;
    for (auto mode : {k::PleIo::Mmap, k::PleIo::Direct}) {
        k::PleTable table;
        k::PleIoOptions io;
        io.mode = mode;
        if (!table.open(path, err, io)) {
            std::fprintf(stderr, "open: %s\n", err.c_str());
            return 1;
        }
        if (std::strcmp(table.format(), "JQ4_K") != 0 || table.rows() != kRows || table.head_dim() != kHd) {
            std::fprintf(stderr, "open gave %s x %llu x %d, expected JQ4_K x %u x %d\n", table.format(),
                         (unsigned long long) table.rows(), table.head_dim(), kRows, kHd);
            return 1;
        }
        check(table, blocks, mode == k::PleIo::Mmap ? "mapped" : "direct", probes, checked, bad);
    }
    std::printf("JQ4_K PLE: %lld rows x %d, max bitwise mismatches %d %s\n", (long long) checked / kHd, kHd, bad,
                bad == 0 ? "PASS" : "FAIL");
    return bad == 0 ? 0 : 1;
}