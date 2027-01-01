// tests/core/asym_sidecar_test.cpp - validation and error-path tests for PLE and expert-spill sidecars (CPU only).
#include "basalt/core/sidecar.hpp"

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

bool write_raw(const std::string& path, const std::vector<uint8_t>& bytes) {
    std::FILE* f = basalt::platform::open_file_utf8(path, "wb");
    if (!f) return false;
    const bool ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
    std::fclose(f);
    return ok;
}

bool says(const std::string& err, const char* what) { return err.find(what) != std::string::npos; }

std::vector<uint8_t> pattern(size_t n, uint32_t seed) {
    std::vector<uint8_t> v(n);
    uint32_t x = seed;
    for (size_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        v[i] = (uint8_t) (x >> 24);
    }
    return v;
}

void test_ple_sidecar(const std::string& prefix) {
    using namespace basalt::core;
    constexpr uint64_t kRows = 128;
    constexpr uint64_t kRowBytes = 170;
    constexpr uint64_t kTableBytes = kRows * kRowBytes;
    const uint8_t digest_a[32] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
                                  17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32};
    const uint8_t digest_b[32] = {9, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
                                  17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32};

    const std::string p_hdr = prefix + "_ple_hdr.bpl";
    const std::string p_raw = prefix + "_ple_raw.bin";
    const std::string p_bad = prefix + "_ple_bad.bpl";
    const std::string p_pack = prefix + "_ple_pack.bin";
    constexpr uint64_t kPackOff = 8192;   // the table's offset inside the pack

    const std::vector<uint8_t> table = pattern(kTableBytes, 7);
    {
        std::vector<uint8_t> pack = pattern(kPackOff + kTableBytes + 4096, 3);
        std::memcpy(pack.data() + kPackOff, table.data(), kTableBytes);
        CHECK(write_raw(p_pack, pack));
    }

    // Valid BASALTPL headered sidecar
    {
        PleSidecarHeader h{};
        std::memcpy(h.magic, kPleSidecarMagic, 8);
        h.version = kSidecarVersion;
        h.row_bytes = kRowBytes;
        h.n_rows = kRows;
        h.data_offset = 4096;
        h.data_bytes = kTableBytes;
        std::memcpy(h.sha256, digest_a, 32);

        std::vector<uint8_t> buf(4096 + kTableBytes, 0);
        std::memcpy(buf.data(), &h, sizeof h);
        std::memcpy(buf.data() + 4096, table.data(), kTableBytes);
        CHECK(write_raw(p_hdr, buf));

        uint64_t off = 999;
        std::string err;
        CHECK(resolve_ple_sidecar(p_hdr, p_pack, kPackOff, kRows, kRowBytes, digest_a, off, err));
        CHECK(off == 4096);
        // Matching against nullptr or zero digest also passes
        CHECK(resolve_ple_sidecar(p_hdr, p_pack, kPackOff, kRows, kRowBytes, nullptr, off, err));
        // Wrong SHA-256 fails fast
        CHECK(!resolve_ple_sidecar(p_hdr, p_pack, kPackOff, kRows, kRowBytes, digest_b, off, err) &&
              says(err, "SHA-256 does not match"));
        // Wrong row_bytes or n_rows fails fast
        CHECK(!resolve_ple_sidecar(p_hdr, p_pack, kPackOff, kRows, kRowBytes + 1, digest_a, off, err) &&
              says(err, "geometry mismatch"));
        CHECK(!resolve_ple_sidecar(p_hdr, p_pack, kPackOff, kRows + 1, kRowBytes, digest_a, off, err) &&
              says(err, "geometry mismatch"));
        // Pointed at the wrong place in the pack: the bytes differ
        CHECK(!resolve_ple_sidecar(p_hdr, p_pack, kPackOff + 4096, kRows, kRowBytes, nullptr, off, err) &&
              says(err, "stale or different copy"));
        CHECK(off == 0);
        // A stale copy: same header and size, the last table byte changed
        buf.back() ^= 0x5A;
        CHECK(write_raw(p_hdr, buf));
        CHECK(!resolve_ple_sidecar(p_hdr, p_pack, kPackOff, kRows, kRowBytes, digest_a, off, err) &&
              says(err, "stale or different copy"));
    }

    // Valid raw exact-size sidecar
    {
        std::vector<uint8_t> raw = table;
        CHECK(write_raw(p_raw, raw));
        uint64_t off = 999;
        std::string err;
        CHECK(resolve_ple_sidecar(p_raw, p_pack, kPackOff, kRows, kRowBytes, digest_a, off, err));
        CHECK(off == 0);
        // A raw file of the right size but other bytes (a different table) rejected
        raw[0] ^= 0x01;
        CHECK(write_raw(p_raw, raw));
        CHECK(!resolve_ple_sidecar(p_raw, p_pack, kPackOff, kRows, kRowBytes, digest_a, off, err) &&
              says(err, "stale or different copy"));
        // Truncated raw sidecar rejected
        raw = table;
        raw.pop_back();
        CHECK(write_raw(p_raw, raw));
        CHECK(!resolve_ple_sidecar(p_raw, p_pack, kPackOff, kRows, kRowBytes, digest_a, off, err) &&
              says(err, "size mismatch"));
    }

    // Bad header cases: unaligned data_offset, truncated payload, wrong version
    {
        PleSidecarHeader h{};
        std::memcpy(h.magic, kPleSidecarMagic, 8);
        h.version = kSidecarVersion;
        h.row_bytes = kRowBytes;
        h.n_rows = kRows;
        h.data_offset = 128;  // not 4096-aligned
        h.data_bytes = kTableBytes;
        std::vector<uint8_t> buf(4096 + kTableBytes, 0);
        std::memcpy(buf.data(), &h, sizeof h);
        std::memcpy(buf.data() + 4096, table.data(), kTableBytes);   // the right bytes: only the header is wrong
        CHECK(write_raw(p_bad, buf));
        uint64_t off = 0;
        std::string err;
        CHECK(!resolve_ple_sidecar(p_bad, p_pack, kPackOff, kRows, kRowBytes, nullptr, off, err) &&
              says(err, "not 4096-byte aligned"));

        h.data_offset = 4096;
        h.version = 99;
        std::memcpy(buf.data(), &h, sizeof h);
        CHECK(write_raw(p_bad, buf));
        CHECK(!resolve_ple_sidecar(p_bad, p_pack, kPackOff, kRows, kRowBytes, nullptr, off, err) &&
              says(err, "unsupported PLE sidecar version"));

        // with the version fixed the same file opens, so the failures above came from the header alone
        h.version = kSidecarVersion;
        std::memcpy(buf.data(), &h, sizeof h);
        CHECK(write_raw(p_bad, buf));
        CHECK(resolve_ple_sidecar(p_bad, p_pack, kPackOff, kRows, kRowBytes, nullptr, off, err));

        buf.resize(4096 + kTableBytes - 1);
        CHECK(write_raw(p_bad, buf));
        CHECK(!resolve_ple_sidecar(p_bad, p_pack, kPackOff, kRows, kRowBytes, nullptr, off, err) &&
              says(err, "truncated"));
    }

    basalt::platform::remove_file(p_hdr);
    basalt::platform::remove_file(p_raw);
    basalt::platform::remove_file(p_bad);
    basalt::platform::remove_file(p_pack);
}

void test_expert_sidecar(const std::string& prefix) {
    using namespace basalt::core;
    constexpr uint64_t kPrimaryBytes = 10u << 20;
    constexpr uint64_t kSecOff = 2u << 20;
    constexpr uint64_t kSecBytes = 4u << 20;
    const uint8_t sha_ok[32] = {0xAA, 0xBB, 0xCC, 0xDD};
    const uint8_t sha_bad[32] = {0x11, 0x22, 0x33, 0x44};

    const std::string p_bsx = prefix + "_exp.bsx";
    const std::string p_sec = prefix + "_exp_sec.bin";
    const std::string p_full = prefix + "_exp_full.bin";
    const std::string p_pack = prefix + "_exp_pack.bin";
    const std::vector<uint8_t> pack = pattern(kPrimaryBytes, 11);
    CHECK(write_raw(p_pack, pack));

    // Valid BASALTXS sidecar with 2 disjoint extents
    {
        ExpertSidecarHeader h{};
        std::memcpy(h.magic, kExpertSidecarMagic, 8);
        h.version = kSidecarVersion;
        h.n_extents = 2;
        h.source_bytes = kSecBytes;
        h.data_offset = 4096;
        std::memcpy(h.section_sha256, sha_ok, 32);

        ExpertSidecarExtent exts[2] = {
            {0, 65536, 4096},
            {1u << 20, 65536, 4096 + 65536},
        };
        std::vector<uint8_t> buf(4096 + 131072, 0);
        std::memcpy(buf.data(), &h, sizeof h);
        std::memcpy(buf.data() + sizeof h, exts, sizeof exts);
        for (const ExpertSidecarExtent& e : exts)
            std::memcpy(buf.data() + e.local_offset, pack.data() + kSecOff + e.section_offset, e.length);
        CHECK(write_raw(p_bsx, buf));

        basalt::platform::DriveSpec ds;
        std::string err;
        CHECK(resolve_expert_sidecar(p_bsx, p_pack, kPrimaryBytes, kSecOff, kSecBytes, sha_ok, ds, err));
        CHECK(!ds.full_coverage);
        CHECK(ds.extents.size() == 2);
        CHECK(ds.extents[0].logical_offset == kSecOff && ds.extents[0].length == 65536 &&
              ds.extents[0].local_offset == 4096);
        CHECK(ds.extents[1].logical_offset == kSecOff + (1u << 20) && ds.extents[1].local_offset == 4096 + 65536);

        // SHA mismatch fails
        CHECK(!resolve_expert_sidecar(p_bsx, p_pack, kPrimaryBytes, kSecOff, kSecBytes, sha_bad, ds, err) &&
              says(err, "SHA-256 does not match"));
        // Wrong section size fails
        CHECK(!resolve_expert_sidecar(p_bsx, p_pack, kPrimaryBytes, kSecOff, kSecBytes + 4096, sha_ok, ds, err) &&
              says(err, "section size mismatch"));

        // A stale copy: the second extent's last byte changed
        buf.back() ^= 0x5A;
        CHECK(write_raw(p_bsx, buf));
        CHECK(!resolve_expert_sidecar(p_bsx, p_pack, kPrimaryBytes, kSecOff, kSecBytes, sha_ok, ds, err) &&
              says(err, "stale or different copy"));
        CHECK(ds.extents.empty());
        buf.back() ^= 0x5A;

        // Overlapping extents rejected
        exts[1].section_offset = 32768;
        std::memcpy(buf.data() + sizeof h, exts, sizeof exts);
        CHECK(write_raw(p_bsx, buf));
        CHECK(!resolve_expert_sidecar(p_bsx, p_pack, kPrimaryBytes, kSecOff, kSecBytes, sha_ok, ds, err) &&
              says(err, "not sorted and disjoint"));

        // Unaligned extent rejected
        exts[1].section_offset = 65536 + 123;
        std::memcpy(buf.data() + sizeof h, exts, sizeof exts);
        CHECK(write_raw(p_bsx, buf));
        CHECK(!resolve_expert_sidecar(p_bsx, p_pack, kPrimaryBytes, kSecOff, kSecBytes, sha_ok, ds, err) &&
              says(err, "not 4096-byte aligned"));
    }

    // Raw section mirror
    {
        std::vector<uint8_t> raw(pack.begin() + kSecOff, pack.begin() + kSecOff + kSecBytes);
        CHECK(write_raw(p_sec, raw));
        basalt::platform::DriveSpec ds;
        std::string err;
        CHECK(resolve_expert_sidecar(p_sec, p_pack, kPrimaryBytes, kSecOff, kSecBytes, nullptr, ds, err));
        CHECK(ds.full_coverage);
        CHECK(ds.logical_base == kSecOff && ds.local_base == 0 && ds.coverage_bytes == kSecBytes);

        // Wrong size rejected
        CHECK(!resolve_expert_sidecar(p_sec, p_pack, kPrimaryBytes, kSecOff, kSecBytes + 4096, nullptr, ds, err) &&
              says(err, "size mismatch"));
        // Right size, first byte different (a mirror of another pack) rejected
        raw[0] ^= 0x01;
        CHECK(write_raw(p_sec, raw));
        CHECK(!resolve_expert_sidecar(p_sec, p_pack, kPrimaryBytes, kSecOff, kSecBytes, nullptr, ds, err) &&
              says(err, "stale or different copy"));
    }

    // Full pack mirror: checked over the experts section it serves
    {
        std::vector<uint8_t> full = pack;
        CHECK(write_raw(p_full, full));
        basalt::platform::DriveSpec ds;
        std::string err;
        CHECK(resolve_expert_sidecar(p_full, p_pack, kPrimaryBytes, kSecOff, kSecBytes, nullptr, ds, err));
        CHECK(ds.full_coverage && ds.logical_base == 0 && ds.local_base == 0 && ds.coverage_bytes == kPrimaryBytes);
        // A difference outside the experts section is not served, so it does not matter
        full[0] ^= 0x01;
        CHECK(write_raw(p_full, full));
        CHECK(resolve_expert_sidecar(p_full, p_pack, kPrimaryBytes, kSecOff, kSecBytes, nullptr, ds, err));
        // The last byte of the experts section is always among the pages checked
        full[kSecOff + kSecBytes - 1] ^= 0x01;
        CHECK(write_raw(p_full, full));
        CHECK(!resolve_expert_sidecar(p_full, p_pack, kPrimaryBytes, kSecOff, kSecBytes, nullptr, ds, err) &&
              says(err, "stale or different copy"));
    }

    basalt::platform::remove_file(p_bsx);
    basalt::platform::remove_file(p_sec);
    basalt::platform::remove_file(p_full);
    basalt::platform::remove_file(p_pack);
}

void test_parse_path_list() {
    using basalt::core::parse_path_list;
    std::vector<std::string> out;
    std::string err;

    CHECK(parse_path_list("", out, err) && out.empty());
    CHECK(parse_path_list(" /a/one.bsx , /b/two.bsx ", out, err) && out.size() == 2 && out[0] == "/a/one.bsx" &&
          out[1] == "/b/two.bsx");
    CHECK(!parse_path_list("/a/one.bsx,,/b/two.bsx", out, err));
    CHECK(!parse_path_list("/a/one.bsx,", out, err));
    CHECK(!parse_path_list(",/a/one.bsx", out, err));
    CHECK(!parse_path_list("/a/one.bsx, /a/one.bsx", out, err));
}

}  // namespace

int main() {
    const std::string prefix = basalt::platform::temp_dir() + "/basalt_asym_sidecar_test";
    test_ple_sidecar(prefix);
    test_expert_sidecar(prefix);
    test_parse_path_list();
    if (g_fail) return 1;
    std::printf("asym_sidecar_test: ok\n");
    return 0;
}
