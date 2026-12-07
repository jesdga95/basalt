// tests/ngram/ple_reader_ram_test.cpp - CPU unit test for PleReader::open_ram (--ple-io ram):
// byte-for-byte parity with Direct reads across misaligned rows, straddles, duplicates, out-of-range
// zero-fill, empty tickets, concurrent issue/collect, mode switching, RAM accounting, the hold and error paths.
#include "basalt/ngram/ple_reader.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace ng = basalt::ngram;

namespace {

int g_fail = 0;
#define CHECK(c, ...)                                                     \
    do {                                                                  \
        if (!(c)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);     \
            std::fprintf(stderr, __VA_ARGS__);                            \
            std::fprintf(stderr, "\n");                                   \
            ++g_fail;                                                     \
        }                                                                 \
    } while (0)

constexpr uint64_t kHeader = 192;   // misaligned offset so rows straddle 4 KiB pages

// The hold a reader is opened with here: it records what it was asked to hold and to let go, and refuses on demand.
struct Held {
    void* region = nullptr;
    uint64_t bytes = 0;
    int holds = 0, releases = 0;
    bool refuse = false;
} g_held;
bool test_hold(void* region, uint64_t bytes, std::string& note) {
    ++g_held.holds;
    if (g_held.refuse) {
        note = "refused by the test";
        return false;
    }
    g_held.region = region;
    g_held.bytes = bytes;
    return true;
}
void test_release(void* region, uint64_t bytes) {
    ++g_held.releases;
    CHECK(region == g_held.region && bytes == g_held.bytes, "release of a region that was not held");
}
const ng::RamHold kHold{test_hold, test_release};

void expected_row(uint32_t row, uint32_t rb, uint8_t* out) {
    for (uint32_t b = 0; b < rb; ++b) out[b] = (uint8_t) ((row * 2654435761u + b * 97u) >> 7);
    if (rb >= 4) std::memcpy(out, &row, 4);
}

bool make_table(const std::filesystem::path& path, uint32_t rows, uint32_t rb) {
    std::ofstream f(path, std::ios::binary);
    std::vector<uint8_t> head(kHeader, 0xAB);
    f.write((const char*) head.data(), (std::streamsize) head.size());
    std::vector<uint8_t> r(rb);
    for (uint32_t i = 0; i < rows; ++i) {
        expected_row(i, rb, r.data());
        f.write((const char*) r.data(), (std::streamsize) rb);
    }
    return (bool) f;
}

bool check_batch(ng::PleReader& rd, const std::vector<uint32_t>& rows, uint32_t n_rows, uint32_t rb,
                 std::vector<uint8_t>* out_copy, const char* what) {
    std::vector<uint8_t> out(rows.size() * rb, 0xCC);
    std::string err;
    const auto t = rd.issue(rows.empty() ? nullptr : rows.data(), rows.size(), rows.empty() ? nullptr : out.data());
    if (!rd.collect(t, err)) {
        CHECK(false, "%s: collect failed: %s", what, err.c_str());
        return false;
    }
    std::vector<uint8_t> want(rb);
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i] >= n_rows) std::memset(want.data(), 0, rb);
        else expected_row(rows[i], rb, want.data());
        if (std::memcmp(want.data(), &out[i * rb], rb) != 0) {
            CHECK(false, "%s: row %u (index %zu) differs", what, rows[i], i);
            return false;
        }
    }
    if (out_copy) *out_copy = std::move(out);
    return true;
}

void test_row_size(const std::filesystem::path& dir, uint32_t rb) {
    const uint32_t n_rows = 2000;   // ~180-352 KiB: spans dozens of 4 KiB pages
    const uint64_t expected_bytes = (uint64_t) n_rows * rb;
    const std::filesystem::path path = dir / ("ple_reader_ram_test_" + std::to_string(rb) + ".bin");
    struct Guard {
        std::filesystem::path p;
        ~Guard() {
            std::error_code ec;
            std::filesystem::remove(p, ec);
        }
    } guard{path};

    CHECK(make_table(path, n_rows, rb), "rb=%u: write temp table", rb);
    const std::string spath = path.string();

    // Build a comprehensive query covering boundaries, straddling pages, duplicates and out-of-range rows.
    std::vector<uint32_t> probe = {0, 1, n_rows - 1, n_rows, n_rows + 7, 0xFFFFFFFFu, 0, 1};
    for (uint32_t i = 0; i < n_rows; ++i) {
        const uint64_t off = kHeader + (uint64_t) i * rb;
        if (off / ng::PAGE != (off + rb - 1) / ng::PAGE) probe.push_back(i);
    }
    std::mt19937 rng(42 + rb);
    for (int i = 0; i < 128; ++i) probe.push_back(rng() % n_rows);

    // Direct mode reference (also tests Direct -> RAM -> Direct transition).
    ng::PleReader rd;
    std::string err;
    CHECK(rd.open(spath, kHeader, n_rows, 16, 256, err, rb), "rb=%u: direct open: %s", rb, err.c_str());
    CHECK(rd.is_open(), "rb=%u: direct is_open", rb);
    CHECK(!rd.locked(), "rb=%u: direct !locked", rb);
    CHECK(rd.ram_bytes() == 0, "rb=%u: direct ram_bytes == 0", rb);
    rd.lock_ram();   // no-op in direct mode
    CHECK(!rd.locked(), "rb=%u: direct lock_ram no-op", rb);
    std::vector<uint8_t> direct_bytes;
    check_batch(rd, probe, n_rows, rb, &direct_bytes, "direct");

    g_held = Held{};
    for (bool lock : {false, true}) {
        const int held_before = g_held.holds;
        CHECK(rd.open_ram(spath, kHeader, n_rows, err, rb, lock, kHold), "rb=%u lock=%d: open_ram: %s", rb, (int) lock, err.c_str());
        CHECK(g_held.releases == held_before, "rb=%u lock=%d: a reopen must let go of what was held", rb, (int) lock);
        CHECK(rd.is_open(), "rb=%u lock=%d: is_open", rb, (int) lock);
        CHECK(rd.row_bytes() == rb, "rb=%u lock=%d: row_bytes", rb, (int) lock);
        CHECK(rd.ram_bytes() == expected_bytes, "rb=%u lock=%d: ram_bytes=%llu want=%llu", rb, (int) lock,
              (unsigned long long) rd.ram_bytes(), (unsigned long long) expected_bytes);
        if (!lock) {
            CHECK(!rd.locked(), "rb=%u: lock=false must report !locked before lock_ram()", rb);
            CHECK(!rd.ram_staged(), "rb=%u: lock=false must defer staging until lock_ram()", rb);
            // Deferred lock_ram() (the attach() path after expert-tier reads finish).
            rd.lock_ram();
            // Idempotent second lock_ram() must not corrupt state or data.
            rd.lock_ram();
        }
        CHECK(rd.ram_staged(), "rb=%u lock=%d: expected anonymous THP staging", rb, (int) lock);
        // The staged table is held once, whole, from its first row (a region on large pages needs no hold).
        CHECK(rd.locked(), "rb=%u lock=%d: the staged table must be held", rb, (int) lock);
        CHECK(g_held.holds - held_before <= 1, "rb=%u lock=%d: held %d times", rb, (int) lock, g_held.holds - held_before);
        if (g_held.holds - held_before == 1)
            CHECK(g_held.region == rd.ram_data() && g_held.bytes >= expected_bytes,
                  "rb=%u lock=%d: the hold got another range than the table", rb, (int) lock);

        // Keep-alive calls are safe no-ops in RAM mode.
        rd.set_keepalive(40.0, 60.0);
        rd.rearm_keepalive();

        // Byte-for-byte parity with Direct mode.
        std::vector<uint8_t> ram_bytes_out;
        check_batch(rd, probe, n_rows, rb, &ram_bytes_out, "ram");
        CHECK(ram_bytes_out == direct_bytes, "rb=%u lock=%d: RAM bytes differ from Direct bytes", rb, (int) lock);

        // Empty ticket (n == 0).
        check_batch(rd, {}, n_rows, rb, nullptr, "ram empty");

        // Stats contract: requests counted, zero SSD reads/bytes.
        const ng::ReaderStats st = rd.snapshot();
        CHECK(st.requests == probe.size(), "rb=%u lock=%d: requests=%llu want=%zu", rb, (int) lock,
              (unsigned long long) st.requests, probe.size());
        CHECK(st.reads == 0 && st.bytes == 0, "rb=%u lock=%d: expected zero SSD reads/bytes", rb, (int) lock);

        // Ticket validation: unknown ticket and double-collect must both fail.
        std::string terr;
        CHECK(!rd.collect(ng::PleReader::Ticket{0}, terr) && !terr.empty(), "rb=%u: collect(0) must fail", rb);
        std::vector<uint8_t> one(rb);
        const uint32_t row0 = 0;
        const auto tk = rd.issue(&row0, 1, one.data());
        CHECK(rd.collect(tk, terr), "rb=%u: first collect must succeed: %s", rb, terr.c_str());
        terr.clear();
        CHECK(!rd.collect(tk, terr) && !terr.empty(), "rb=%u: double collect must fail", rb);

        // Concurrent issue/collect across threads.
        std::atomic<int> bad{0};
        std::vector<std::thread> threads;
        for (int t = 0; t < 4; ++t) {
            threads.emplace_back([&, t] {
                std::mt19937 trng(1000u + (uint32_t) t * 97u + rb);
                std::vector<uint32_t> batch(32);
                std::vector<uint8_t> buf(batch.size() * rb);
                std::vector<uint8_t> want(rb);
                for (int iter = 0; iter < 40; ++iter) {
                    for (size_t i = 0; i < batch.size(); ++i)
                        batch[i] = (i % 7 == 0) ? (n_rows + (uint32_t) i) : (trng() % n_rows);
                    const auto ctk = rd.issue(batch.data(), batch.size(), buf.data());
                    std::string cerr;
                    if (!rd.collect(ctk, cerr)) { ++bad; return; }
                    for (size_t i = 0; i < batch.size(); ++i) {
                        if (batch[i] >= n_rows) std::memset(want.data(), 0, rb);
                        else expected_row(batch[i], rb, want.data());
                        if (std::memcmp(want.data(), &buf[i * rb], rb) != 0) { ++bad; return; }
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
        CHECK(bad.load() == 0, "rb=%u lock=%d: concurrent issue/collect had %d failures", rb, (int) lock, bad.load());
    }

    // Reopen in Direct mode directly from RAM mode without explicit close().
    CHECK(rd.open(spath, kHeader, n_rows, 8, 64, err, rb), "rb=%u: direct reopen: %s", rb, err.c_str());
    CHECK(rd.ram_bytes() == 0 && !rd.locked() && !rd.ram_staged(), "rb=%u: direct reopen state", rb);
    CHECK(g_held.releases == g_held.holds, "rb=%u: a reopen must let go of what was held", rb);
    check_batch(rd, probe, n_rows, rb, nullptr, "direct reopen");

    rd.close();
    CHECK(!rd.is_open() && rd.ram_bytes() == 0 && !rd.locked() && !rd.ram_staged(), "rb=%u: closed state", rb);
}

// Exercises the aligned O_DIRECT streaming path across > 2 MiB (multiple THP pages) with a non-4 KiB tail,
// lazy concurrent issue() before lock_ram(), and a zero-row table.
void test_aligned_huge_and_lazy(const std::filesystem::path& dir) {
    constexpr uint64_t kAlignedOff = 4096;
    constexpr uint32_t kRb = 144;         // IQ4_NL Engram row (256 values)
    constexpr uint32_t kRows = 30001;     // 4,320,144 B (> 4 MiB, non-4 KiB tail = 144 B)
    const std::filesystem::path path = dir / "ple_reader_ram_test_aligned_4m.bin";
    struct Guard {
        std::filesystem::path p;
        ~Guard() {
            std::error_code ec;
            std::filesystem::remove(p, ec);
        }
    } guard{path};

    {
        std::ofstream f(path, std::ios::binary);
        std::vector<uint8_t> head(kAlignedOff, 0x5A);
        f.write((const char*) head.data(), (std::streamsize) head.size());
        std::vector<uint8_t> buf((size_t) kRows * kRb);
        for (uint32_t i = 0; i < kRows; ++i) expected_row(i, kRb, buf.data() + (size_t) i * kRb);
        f.write((const char*) buf.data(), (std::streamsize) buf.size());
        CHECK((bool) f, "aligned 4 MiB: write temp table");
    }

    const std::vector<uint32_t> probe = {0, 1, 28, 29, 14563, 14564, kRows - 2, kRows - 1, kRows};
    ng::PleReader rd;
    std::string err;

    // 1. Aligned offset + > 4 MiB + non-4 KiB tail with immediate lock=true.
    CHECK(rd.open_ram(path.string(), kAlignedOff, kRows, err, kRb, /*lock=*/true, kHold),
          "aligned 4 MiB: open_ram(lock=true): %s", err.c_str());
    CHECK(rd.ram_staged(), "aligned 4 MiB: expected anonymous THP staging");
    CHECK(rd.ram_bytes() == (uint64_t) kRows * kRb, "aligned 4 MiB: ram_bytes");
    check_batch(rd, probe, kRows, kRb, nullptr, "aligned 4 MiB lock=true");

    // 2. Lazy staging on concurrent issue() when caller skips lock_ram(), followed by lock_ram(): staging alone holds
    // nothing.
    rd.close();
    g_held = Held{};
    CHECK(rd.open_ram(path.string(), kAlignedOff, kRows, err, kRb, /*lock=*/false, kHold),
          "aligned 4 MiB: open_ram(lock=false): %s", err.c_str());
    CHECK(!rd.ram_staged() && !rd.locked(), "aligned 4 MiB: deferred state before first issue");
    std::atomic<int> bad{0};
    std::vector<std::thread> th;
    for (int t = 0; t < 4; ++t) {
        th.emplace_back([&] {
            if (!check_batch(rd, probe, kRows, kRb, nullptr, "lazy concurrent issue")) ++bad;
        });
    }
    for (auto& t : th) t.join();
    CHECK(bad.load() == 0, "aligned 4 MiB: lazy concurrent issue failed");
    CHECK(rd.ram_staged(), "aligned 4 MiB: expected staged after lazy issue");
    CHECK(g_held.holds == 0 && !rd.locked(), "aligned 4 MiB: a lazy stage must not hold");
    rd.lock_ram();
    CHECK(rd.locked(), "aligned 4 MiB: held after deferred lock_ram");
    check_batch(rd, probe, kRows, kRb, nullptr, "aligned 4 MiB after deferred lock_ram");

    // 3. A hold that is refused leaves the table staged, readable and not locked, with nothing to let go.
    rd.close();
    g_held = Held{};
    g_held.refuse = true;
    CHECK(rd.open_ram(path.string(), kAlignedOff, kRows, err, kRb, /*lock=*/true, kHold),
          "refused hold: open_ram: %s", err.c_str());
    if (g_held.holds == 1) CHECK(!rd.locked(), "refused hold: the table must not read as locked");
    CHECK(rd.ram_staged(), "refused hold: the table stays staged");
    check_batch(rd, probe, kRows, kRb, nullptr, "refused hold");
    rd.close();
    CHECK(g_held.releases == 0, "refused hold: nothing was held, nothing is let go");

    // 4. Zero-row table.
    g_held = Held{};
    CHECK(rd.open_ram(path.string(), kAlignedOff, 0, err, kRb, /*lock=*/true, kHold), "zero-row: open_ram: %s", err.c_str());
    CHECK(rd.is_open() && rd.ram_bytes() == 0 && !rd.ram_staged() && !rd.locked(), "zero-row: state");
    check_batch(rd, {0, 5}, 0, kRb, nullptr, "zero-row out-of-range");
    rd.close();
    CHECK(g_held.holds == 0 && g_held.releases == 0, "zero-row: nothing to hold");
}

// Exercises the multi-worker parallel streaming path across multiple 16 MiB chunks plus a non-4 KiB tail.
void test_parallel_multichunk(const std::filesystem::path& dir) {
    constexpr uint64_t kAlignedOff = 4096;
    constexpr uint32_t kRb = 144;
    constexpr uint32_t kRows = 247553;   // 35,647,632 B (~34.0 MiB: 3 x 16 MiB chunks + non-4 KiB tail)
    const std::filesystem::path path = dir / "ple_reader_ram_test_34m.bin";
    struct Guard {
        std::filesystem::path p;
        ~Guard() {
            std::error_code ec;
            std::filesystem::remove(p, ec);
        }
    } guard{path};

    {
        std::ofstream f(path, std::ios::binary);
        std::vector<uint8_t> head(kAlignedOff, 0x3C);
        f.write((const char*) head.data(), (std::streamsize) head.size());
        std::vector<uint8_t> buf((size_t) kRows * kRb);
        for (uint32_t i = 0; i < kRows; ++i) expected_row(i, kRb, buf.data() + (size_t) i * kRb);
        f.write((const char*) buf.data(), (std::streamsize) buf.size());
        CHECK((bool) f, "parallel 34 MiB: write temp table");
    }

    // Probe start, 16 MiB boundary (row 116508..116509), 32 MiB boundary (row 233016..233017), and unaligned tail.
    const std::vector<uint32_t> probe = {
        0, 1, 116507, 116508, 116509, 233015, 233016, 233017, kRows - 2, kRows - 1, kRows
    };
    ng::PleReader rd;
    std::string err;
    CHECK(rd.open_ram(path.string(), kAlignedOff, kRows, err, kRb, /*lock=*/true, kHold),
          "parallel 34 MiB: open_ram: %s", err.c_str());
    CHECK(rd.ram_staged() && rd.ram_bytes() == (uint64_t) kRows * kRb, "parallel 34 MiB: state");
    check_batch(rd, probe, kRows, kRb, nullptr, "parallel 34 MiB aligned");

    // Also exercise unaligned offset across multiple 16 MiB chunks (parallel buffered + advise_dontneed path).
    CHECK(rd.open_ram(path.string(), kAlignedOff + 144, kRows - 1, err, kRb, /*lock=*/false, kHold),
          "parallel 34 MiB unaligned: open_ram: %s", err.c_str());
    rd.lock_ram();
    CHECK(rd.ram_staged() && rd.ram_bytes() == (uint64_t) (kRows - 1) * kRb, "parallel 34 MiB unaligned: state");
    const std::vector<uint32_t> probe_u = {0, 116507, 116508, 233015, 233016, kRows - 2};
    std::vector<uint8_t> raw(probe_u.size() * kRb, 0xCC);
    auto tk = rd.issue(probe_u.data(), probe_u.size(), raw.data());
    CHECK(rd.collect(tk, err), "parallel 34 MiB unaligned: collect: %s", err.c_str());
    std::vector<uint8_t> exp(kRb);
    for (size_t i = 0; i < probe_u.size(); ++i) {
        expected_row(probe_u[i] + 1, kRb, exp.data());
        CHECK(std::memcmp(raw.data() + i * kRb, exp.data(), kRb) == 0,
              "parallel 34 MiB unaligned: row %u mismatch", probe_u[i]);
    }
    rd.close();
}

void test_errors(const std::filesystem::path& dir) {
    const std::filesystem::path path = dir / "ple_reader_ram_test_err.bin";
    struct Guard {
        std::filesystem::path p;
        ~Guard() {
            std::error_code ec;
            std::filesystem::remove(p, ec);
        }
    } guard{path};
    CHECK(make_table(path, 16, 96), "write err table");

    ng::PleReader rd;
    std::string err;

    CHECK(!rd.open_ram((dir / "does_not_exist_ple_ram.bin").string(), 0, 1, err, 96, false, kHold) && !err.empty(),
          "missing file must fail");
    CHECK(!rd.is_open() && rd.ram_bytes() == 0, "failed open leaves reader closed");

    err.clear();
    CHECK(!rd.open_ram(path.string(), kHeader, 16, err, 0, false, kHold) && !err.empty(), "row_bytes == 0 must fail");
    err.clear();
    CHECK(!rd.open_ram(path.string(), kHeader, 16, err, ng::PAGE + 1, false, kHold) && !err.empty(), "row_bytes > PAGE must fail");
    err.clear();
    CHECK(!rd.open_ram(path.string(), kHeader, UINT64_MAX / 96 + 1, err, 96, false, kHold) && !err.empty(), "n_rows overflow must fail");
    err.clear();
    CHECK(!rd.open_ram(path.string(), kHeader, 17, err, 96, false, kHold) && !err.empty(), "table past EOF must fail");
    err.clear();
    CHECK(!rd.open_ram(path.string(), kHeader + 16 * 96 + 1, 0, err, 96, false, kHold) && !err.empty(), "offset past EOF must fail");
}

}  // namespace

int main() {
    const auto tag = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / ("basalt_ple_ram_" + tag);
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        std::fprintf(stderr, "cannot create temp dir %s: %s\n", dir.string().c_str(), ec.message().c_str());
        return 2;
    }

    for (uint32_t rb : {ng::ROW_BYTES, 96u, 176u}) test_row_size(dir, rb);
    test_aligned_huge_and_lazy(dir);
    test_parallel_multichunk(dir);
    test_errors(dir);

    std::filesystem::remove_all(dir, ec);
    if (g_fail == 0) std::printf("ple_reader_ram_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
