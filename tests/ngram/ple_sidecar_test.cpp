// tests/ngram/ple_sidecar_test.cpp - isolated --ple-path sidecar bit-exact parity and error checks (CPU only).
#include "basalt/core/sidecar.hpp"
#include "basalt/ngram/ple_reader.hpp"
#include "basalt/platform/file.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

bool write_file(const std::string& path, const std::vector<uint8_t>& bytes) {
    std::FILE* f = basalt::platform::open_file_utf8(path, "wb");
    if (!f) return false;
    const bool ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
    std::fclose(f);
    return ok;
}

void verify_row_width(const std::string& prefix, uint32_t row_bytes) {
    using basalt::core::kPleSidecarMagic;
    using basalt::core::kSidecarVersion;
    using basalt::core::PleSidecarHeader;
    using basalt::core::resolve_ple_sidecar;
    using basalt::ngram::PleReader;

    constexpr uint64_t kRows = 2048;
    constexpr uint64_t kPackOffset = 8192;  // simulated in-pack table offset
    const uint64_t table_bytes = kRows * (uint64_t) row_bytes;

    std::vector<uint8_t> table((size_t) table_bytes);
    for (size_t i = 0; i < table.size(); ++i) table[i] = (uint8_t) (splitmix64(i + row_bytes * 997ull) & 0xFFu);

    // Monolithic pack file (table at kPackOffset)
    const std::string p_pack = prefix + "_pack_" + std::to_string(row_bytes) + ".bin";
    {
        std::vector<uint8_t> pack((size_t) (kPackOffset + table_bytes + 4096), 0xCC);
        std::memcpy(pack.data() + kPackOffset, table.data(), (size_t) table_bytes);
        CHECK(write_file(p_pack, pack));
    }

    // BASALTPL headered sidecar file
    const std::string p_hdr = prefix + "_ple_" + std::to_string(row_bytes) + ".bpl";
    {
        PleSidecarHeader h{};
        std::memcpy(h.magic, kPleSidecarMagic, 8);
        h.version = kSidecarVersion;
        h.row_bytes = row_bytes;
        h.n_rows = kRows;
        h.data_offset = 4096;
        h.data_bytes = table_bytes;
        std::vector<uint8_t> buf((size_t) (4096 + table_bytes), 0);
        std::memcpy(buf.data(), &h, sizeof h);
        std::memcpy(buf.data() + 4096, table.data(), (size_t) table_bytes);
        CHECK(write_file(p_hdr, buf));
    }

    // Raw exact-size sidecar file
    const std::string p_raw = prefix + "_ple_" + std::to_string(row_bytes) + ".raw";
    CHECK(write_file(p_raw, table));

    uint64_t hdr_off = 0, raw_off = 999;
    std::string err;
    CHECK(resolve_ple_sidecar(p_hdr, p_pack, kPackOffset, kRows, row_bytes, nullptr, hdr_off, err) && hdr_off == 4096);
    CHECK(resolve_ple_sidecar(p_raw, p_pack, kPackOffset, kRows, row_bytes, nullptr, raw_off, err) && raw_off == 0);

    PleReader r_pack, r_hdr, r_raw;
    CHECK(r_pack.open(p_pack, kPackOffset, kRows, 64, 0, err, row_bytes, /*backing_fd=*/-1, /*mapped_elsewhere=*/true));
    CHECK(r_hdr.open(p_hdr, hdr_off, kRows, 64, 0, err, row_bytes, /*backing_fd=*/-1, /*mapped_elsewhere=*/false));
    CHECK(r_raw.open(p_raw, raw_off, kRows, 64, 0, err, row_bytes, /*backing_fd=*/-1, /*mapped_elsewhere=*/false));

    // Scattered query covering page-straddling rows + out-of-range row (must return zeros identically)
    std::vector<uint32_t> query;
    for (uint32_t i = 0; i < 64; ++i) query.push_back((uint32_t) (splitmix64(i + 17) % kRows));
    query.push_back((uint32_t) kRows + 5);  // out of range -> zeros

    std::vector<uint8_t> out_pack(query.size() * row_bytes, 0xAA);
    std::vector<uint8_t> out_hdr(query.size() * row_bytes, 0xBB);
    std::vector<uint8_t> out_raw(query.size() * row_bytes, 0xCC);

    const auto t_pack = r_pack.issue(query.data(), query.size(), out_pack.data());
    const auto t_hdr = r_hdr.issue(query.data(), query.size(), out_hdr.data());
    const auto t_raw = r_raw.issue(query.data(), query.size(), out_raw.data());
    CHECK(r_pack.collect(t_pack, err));
    CHECK(r_hdr.collect(t_hdr, err));
    CHECK(r_raw.collect(t_raw, err));

    CHECK(out_pack == out_hdr);
    CHECK(out_pack == out_raw);
    for (size_t i = 0; i < query.size(); ++i) {
        const uint8_t* got = out_hdr.data() + i * row_bytes;
        if (query[i] < kRows) {
            CHECK(std::memcmp(got, table.data() + (size_t) query[i] * row_bytes, row_bytes) == 0);
        } else {
            for (uint32_t b = 0; b < row_bytes; ++b) CHECK(got[b] == 0);
        }
    }

    r_pack.close();
    r_hdr.close();
    r_raw.close();
    basalt::platform::remove_file(p_pack);
    basalt::platform::remove_file(p_hdr);
    basalt::platform::remove_file(p_raw);
}

}  // namespace

int main() {
    const std::string prefix = basalt::platform::temp_dir() + "/basalt_ple_sidecar_test";
    for (uint32_t rb : {90u, 96u, 144u, 160u, 170u, 320u}) verify_row_width(prefix, rb);
    if (g_fail) return 1;
    std::printf("ple_sidecar_test: ok\n");
    return 0;
}
