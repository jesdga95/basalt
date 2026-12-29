// tests/ngram/ple_reader_test.cpp - the direct SSD row reader against ground truth.
//
//   ple_reader_test --selftest [--dir D]        synthetic table file; CPU and disk only, no model, no GPU
//   ple_reader_test --gguf SHARD2 [--rows N]    the real table: Direct vs Mmap bytes for N random rows (+ the
//                                               16 rows of every token in --tokens FILE), with read latencies
//
// Every row the synthetic table holds encodes its own index, so a wrong offset, a straddle mishandled or a
// dedup slot mixed up shows as a mismatch rather than as plausible data.
#include "basalt/artifact/dequant.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/ngram/ple_reader.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace ng = basalt::ngram;
namespace k = basalt::kernels;
using basalt::platform::now_us;

namespace {

int g_fail = 0;
#define CHECK(c, ...)                                            \
    do {                                                         \
        if (!(c)) {                                              \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                   \
            std::fprintf(stderr, "\n");                          \
            ++g_fail;                                            \
        }                                                        \
    } while (0)

constexpr uint64_t HEADER = 192;   // the real shard's data offset, so rows are misaligned the same way

void expected_row(uint32_t row, uint32_t rb, uint8_t* out) {
    for (uint32_t b = 0; b < rb; ++b) out[b] = (uint8_t) ((row * 2654435761u + b * 97u) >> 7);
    std::memcpy(out, &row, 4);
}

bool make_table(const std::string& path, uint32_t rows, uint32_t rb) {
    std::ofstream f(path, std::ios::binary);
    std::vector<uint8_t> head(HEADER, 0xAB);
    f.write((const char*) head.data(), (std::streamsize) head.size());
    std::vector<uint8_t> r(rb);
    for (uint32_t i = 0; i < rows; ++i) {
        expected_row(i, rb, r.data());
        f.write((const char*) r.data(), rb);
    }
    return (bool) f;
}

bool check_rows(ng::PleReader& rd, const std::vector<uint32_t>& rows, uint32_t n_rows, uint32_t rb, const char* what) {
    std::vector<uint8_t> out(rows.size() * rb, 0xCC);
    std::string err;
    const auto t = rd.issue(rows.data(), rows.size(), out.data());
    if (!rd.collect(t, err)) { CHECK(false, "%s: collect failed: %s", what, err.c_str()); return false; }
    std::vector<uint8_t> want(rb);
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i] >= n_rows) std::memset(want.data(), 0, rb);
        else expected_row(rows[i], rb, want.data());
        if (std::memcmp(want.data(), &out[i * rb], rb) != 0) {
            CHECK(false, "%s: row %u (index %zu) differs", what, rows[i], i);
            return false;
        }
    }
    return true;
}

// row_bytes: ng::ROW_BYTES (90, IQ4_NL) is the production default; 110 (Q5_0), 120 (Q5_1), 170 (Q8_0), 320 (BF16)
// and 176 (a Q5_K deepseek41 Engram row) are run too, through the exact same generic row_bytes path -- nothing here
// is IQ4_NL-specific, so a second row size is the correctness evidence for the generic path.
int selftest(const std::string& dir, uint32_t rb) {
    const uint32_t N = 500000;                          // 45 MB: large enough for thousands of distinct pages
    const std::string path = dir + "/ple_reader_selftest_" + std::to_string(rb) + ".bin";
    if (!make_table(path, N, rb)) { std::fprintf(stderr, "cannot write %s\n", path.c_str()); return 2; }
    std::mt19937 rng(7);
    for (uint64_t cache : {0ull, 4096ull}) {
        for (uint32_t inflight : {1u, 8u, 64u}) {
            ng::PleReader rd;
            std::string err;
            CHECK(rd.open(path, HEADER, N, inflight, cache, err, rb), "open: %s", err.c_str());
            // decode-shaped tickets: 16 random rows
            for (int t = 0; t < 200; ++t) {
                std::vector<uint32_t> rows(16);
                for (auto& r : rows) r = rng() % N;
                check_rows(rd, rows, N, rb, "decode");
            }
            // rows that straddle a 4 KiB boundary: byte offset of row r is HEADER + rb * r
            std::vector<uint32_t> straddle;
            for (uint32_t r = 0; r < N && straddle.size() < 64; ++r) {
                const uint64_t a = HEADER + (uint64_t) r * rb;
                if (a / 4096 != (a + rb - 1) / 4096) straddle.push_back(r);
            }
            check_rows(rd, straddle, N, rb, "straddle");
            // duplicates, neighbours on one page, the first and last rows, and out-of-range rows
            check_rows(rd, {5, 5, 6, 7, 5, 0, N - 1, N, 0xFFFFFFFFu, 44, 45}, N, rb, "dedup/edges");
            // a prefill-shaped ticket much larger than the in-flight window
            std::vector<uint32_t> bulk(20000);
            for (auto& r : bulk) r = rng() % N;
            check_rows(rd, bulk, N, rb, "bulk");
            // two tickets in flight at once, collected in reverse order
            std::vector<uint32_t> a(16), b(16);
            for (auto& r : a) r = rng() % N;
            for (auto& r : b) r = rng() % N;
            std::vector<uint8_t> oa(16 * rb), ob(16 * rb);
            const auto ta = rd.issue(a.data(), 16, oa.data());
            const auto tb = rd.issue(b.data(), 16, ob.data());
            CHECK(rd.collect(tb, err) && rd.collect(ta, err), "two tickets: %s", err.c_str());
            std::vector<uint8_t> want(rb);
            for (int i = 0; i < 16; ++i) {
                expected_row(a[i], rb, want.data());
                CHECK(!std::memcmp(want.data(), &oa[i * rb], rb), "ticket a row %d", i);
                expected_row(b[i], rb, want.data());
                CHECK(!std::memcmp(want.data(), &ob[i * rb], rb), "ticket b row %d", i);
            }
            if (cache > 0) CHECK(rd.stats().cache_hits > 0, "the row cache never hit");
            CHECK(rd.cache_size() <= rd.cache_capacity(), "row cache exceeded its bound");
        }
    }
    {
        const auto backing = basalt::platform::OpenedFile::open(path);
        CHECK(backing != nullptr, "open the table descriptor");
        ng::PleReader rd;
        std::string err;
        CHECK(backing && rd.open(path + ".missing", HEADER, N, 8, 0, err, rb, backing->fd()),
              "read descriptor-backed PLE with a missing path: %s", err.c_str());
        if (rd.is_open()) check_rows(rd, {0, 5, N - 1}, N, rb, "descriptor-backed data");
    }
    // uint64 wraparound bounds checks in open() and straddle-tail page deduplication
    {
        ng::PleReader rd;
        std::string err;
        const uint64_t wrap_rows = (~0ull / (uint64_t) rb) + 2;
        CHECK(!rd.open(path, HEADER, wrap_rows, 8, 0, err, rb), "open() must reject n_rows * row_bytes uint64 wrap");
        CHECK(!rd.open(path, ~0ull - 16, 1, 8, 0, err, rb), "open() must reject table_offset + bytes uint64 wrap");
        CHECK(rd.open(path, HEADER, N, 8, 0, err, rb), "open for straddle dedup: %s", err.c_str());
        uint32_t strad_r = 0;
        for (uint32_t r = 0; r + 1 < N; ++r) {
            const uint64_t a = HEADER + (uint64_t) r * rb;
            if (a / 4096 != (a + rb - 1) / 4096) { strad_r = r; break; }
        }
        // strad_r straddles pages P and P+1; strad_r+1 starts on page P+1 -> only 2 unique pages must be read, not 3.
        rd.reset_stats();
        check_rows(rd, {strad_r, strad_r + 1}, N, rb, "straddle+next dedup");
        CHECK(rd.stats().reads == 2, "straddling row + next-page row issued %llu reads (expected 2)",
              (unsigned long long) rd.stats().reads);
    }
    // fault injection: a 3 ms delay must be observed, and must not change the bytes
    {
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path, HEADER, N, 16, 0, err, rb), "open: %s", err.c_str());
        // ready(): false while a ticket's reads are held back, true once they are collected
        rd.set_injected_delay_us(50000);
        {
            std::vector<uint32_t> held = {0, 1, 2, 3};
            std::vector<uint8_t> out(held.size() * rb);
            const auto th = rd.issue(held.data(), held.size(), out.data());
            CHECK(!rd.ready(th), "a ticket with reads in flight reports ready");
            CHECK(rd.collect(th, err), "held ticket: %s", err.c_str());
            CHECK(rd.ready(th), "a collected ticket does not report ready");
        }
        rd.set_injected_delay_us(3000);
        std::vector<uint32_t> rows(16);
        for (auto& r : rows) r = rng() % N;
        const double t0 = now_us();
        check_rows(rd, rows, N, rb, "delayed");
        CHECK(now_us() - t0 >= 3000, "injected delay not observed (%.0f us)", now_us() - t0);
        CHECK(rd.stats().late_injected > 0, "no read was held back");
    }
    // keep-alive: while rows are asked for, a page goes out after `period` without a read; it stops once the
    // window after the last issue has passed, starts again with the next issue (even one the row cache serves),
    // and never shows up as a row read or changes a row
    {
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path, HEADER, N, 16, 4096, err, rb), "open: %s", err.c_str());
        rd.set_keepalive(20.0, 0.5);
        std::vector<uint32_t> rows(16);
        for (auto& r : rows) r = rng() % N;
        check_rows(rd, rows, N, rb, "keep-alive, first ticket");
        const uint64_t reads0 = rd.snapshot().reads;
        const auto nap = [](int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); };
        nap(300);
        const uint64_t k1 = rd.snapshot().keepalive_reads;
        CHECK(k1 >= 8 && k1 <= 20, "keep-alive: %llu reads in 300 ms at a 20 ms period", (unsigned long long) k1);
        CHECK(rd.snapshot().reads == reads0, "keep-alive reads were counted as row reads");
        nap(600);                                          // the 0.5 s window has passed
        const uint64_t k2 = rd.snapshot().keepalive_reads;
        nap(300);
        const uint64_t k3 = rd.snapshot().keepalive_reads;
        CHECK(k3 == k2, "keep-alive went on after the window (%llu -> %llu)", (unsigned long long) k2,
              (unsigned long long) k3);
        CHECK(k2 <= k1 + 20, "keep-alive: %llu reads by the end of a 0.5 s window", (unsigned long long) k2);
        check_rows(rd, rows, N, rb, "keep-alive, cached ticket");   // the row cache serves all 16: no row read
        CHECK(rd.snapshot().reads == reads0, "cached rows were read again");
        nap(200);
        CHECK(rd.snapshot().keepalive_reads >= k3 + 5, "the keep-alive did not start again (%llu -> %llu)",
              (unsigned long long) k3, (unsigned long long) rd.snapshot().keepalive_reads);
        std::vector<uint32_t> more(2000);
        for (auto& r : more) r = rng() % N;
        check_rows(rd, more, N, rb, "keep-alive, rows afterwards");
        rd.set_keepalive(0, 0.5);                           // off
        const uint64_t k4 = rd.snapshot().keepalive_reads;
        nap(200);
        CHECK(rd.snapshot().keepalive_reads <= k4 + 1, "keep-alive went on after it was turned off");
        // a window that lapsed with no request starts again on rearm_keepalive, with no issue
        rd.set_keepalive(20.0, 0.3);
        nap(500);
        const uint64_t k5 = rd.snapshot().keepalive_reads;
        nap(150);
        CHECK(rd.snapshot().keepalive_reads == k5, "keep-alive went on after the window lapsed");
        rd.rearm_keepalive();
        nap(150);
        CHECK(rd.snapshot().keepalive_reads >= k5 + 3, "rearm_keepalive did not start the window again (%llu -> %llu)",
              (unsigned long long) k5, (unsigned long long) rd.snapshot().keepalive_reads);
        rd.reset_stats();
        CHECK(rd.snapshot().keepalive_reads == 0 && rd.snapshot().keepalive_us_max == 0, "reset_stats kept keep-alive counts");
    }
    std::filesystem::remove(path);
    std::printf("ple_reader selftest (row_bytes=%u): %s\n", rb, g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}

// A decode-shaped thread (prefetch a window's tokens, then gather exactly those) beside a prompt-shaped thread
// (large gather_rows requests) on one table: every result must equal the mapped table's, and neither side may
// see a ticket error.
void stress(k::PleTable& mm, k::PleTable& direct, double secs) {
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> n_decode{0}, n_prompt{0};
    const uint64_t N = direct.rows();
    auto expect = [&](const uint32_t* rows, size_t tokens, const std::vector<float>& got, const char* who) {
        std::vector<float> ref(k::NG_N_EMBD);
        for (size_t t = 0; t < tokens; ++t) {
            mm.gather(rows + t * k::PLE_N_HEADS, ref.data());
            CHECK(!std::memcmp(ref.data(), got.data() + t * k::NG_N_EMBD, ref.size() * sizeof(float)), "%s: token %zu differs", who, t);
        }
    };
    std::thread dec([&] {
        std::mt19937_64 rng(1);
        while (!stop.load()) {
            const size_t T = 1 + rng() % 8;
            std::vector<uint32_t> rows(T * k::PLE_N_HEADS);
            for (auto& r : rows) r = (uint32_t) (rng() % N);
            for (size_t t = 0; t < T; ++t) direct.prefetch_rows(rows.data() + t * k::PLE_N_HEADS);
            std::vector<float> out(T * k::NG_N_EMBD);
            std::string err;
            if (!direct.gather_batch(rows.data(), T, out.data(), err)) { CHECK(false, "decode gather_batch: %s", err.c_str()); break; }
            expect(rows.data(), T, out, "decode");
            ++n_decode;
        }
    });
    std::thread pre([&] {
        std::mt19937_64 rng(2);
        while (!stop.load()) {
            const size_t T = 64 + rng() % 192;
            std::vector<uint32_t> rows(T * k::PLE_N_HEADS);
            for (auto& r : rows) r = (uint32_t) (rng() % N);
            std::vector<float> out(T * k::NG_N_EMBD);
            std::string err;
            if (!direct.gather_rows(rows.data(), T, out.data(), err)) { CHECK(false, "prompt gather_rows: %s", err.c_str()); break; }
            expect(rows.data(), T, out, "prompt");
            ++n_prompt;
        }
    });
    std::this_thread::sleep_for(std::chrono::duration<double>(secs));
    stop.store(true);
    dec.join();
    pre.join();
    std::printf("stress %.0f s: %llu decode gathers, %llu prompt gathers\n", secs, (unsigned long long) n_decode.load(),
                (unsigned long long) n_prompt.load());
}

int real(const std::string& gguf, int n_random, const std::string& tokens_path, uint32_t inflight, bool direct_first,
         bool direct_only, double stress_secs) {
    k::PleTable mm, direct;
    std::string err;
    basalt::core::ModelFile container;   // a .basalt file serves its source tensors as a GGUF view
    if (gguf.size() > 7 && gguf.compare(gguf.size() - 7, 7, ".basalt") == 0 &&
        (!container.open(gguf, err) || !container.load_meta(err) || !container.register_gguf_view(err))) {
        std::fprintf(stderr, "container open: %s\n", err.c_str());
        return 2;
    }
    k::PleIoOptions mo;
    mo.mode = k::PleIo::Mmap;
    k::PleIoOptions dopt;
    dopt.cache_rows = 0;                               // measure the SSD, not the cache
    dopt.max_inflight = inflight;
    // `--direct-only` measures the direct path with NO mapping of the file alive anywhere in the process: a
    // live section on the same file forces the file system to keep cached and non-cached views coherent.
    if (!direct_only && !mm.open(gguf, err, mo)) { std::fprintf(stderr, "mmap open: %s\n", err.c_str()); return 2; }
    if (!direct.open(gguf, err, dopt)) { std::fprintf(stderr, "direct open: %s\n", err.c_str()); return 2; }
    std::vector<std::vector<uint32_t>> tickets;
    std::mt19937_64 rng(11);
    for (int t = 0; t < n_random / 16; ++t) {
        std::vector<uint32_t> r(16);
        for (auto& x : r) x = (uint32_t) (rng() % direct.rows());
        tickets.push_back(r);
    }
    if (!tokens_path.empty()) {
        std::ifstream f(tokens_path);
        std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        for (char& c : text) if (c == ',') c = ' ';
        std::istringstream in(text);
        std::vector<int32_t> ids;
        for (int32_t v; in >> v;) ids.push_back(v);
        const k::PleConsts C = k::ple_artifact_consts();
        for (size_t i = 0; i < ids.size(); ++i) {
            const int32_t prev[2] = {i >= 2 ? ids[i - 2] : k::TOKEN_NULL, i >= 1 ? ids[i - 1] : k::TOKEN_NULL};
            std::vector<uint32_t> r(16);
            k::ngram_rows(&ids[i], prev, 1, C, r.data());
            tickets.push_back(r);
        }
    }
    std::vector<float> a(k::NG_N_EMBD), b(k::NG_N_EMBD);
    double t_mm = 0, t_dir = 0, t_issue = 0;
    for (const auto& r : tickets) {
        for (int pass = 0; pass < 2; ++pass) {
            const bool do_direct = (pass == 0) == direct_first;
            const double t0 = now_us();
            if (!do_direct) {
                if (direct_only) continue;
                mm.gather(r.data(), a.data());
                t_mm += now_us() - t0;
            } else {
                const double ti = now_us();
                const bool issued = direct.issue(r.data());
                t_issue += now_us() - ti;
                if (!issued || !direct.collect(b.data(), err)) {
                    std::fprintf(stderr, "direct: %s\n", err.c_str());
                    return 1;
                }
                t_dir += now_us() - t0;
            }
        }
        if (!direct_only)
            CHECK(!std::memcmp(a.data(), b.data(), a.size() * sizeof(float)), "token rows differ between mmap and direct");
    }
    if (stress_secs > 0 && !direct_only) stress(mm, direct, stress_secs);
    std::printf("tokens %zu: mmap %.1f us/token, direct %.1f us/token (issue on this thread %.1f us)\n%s\n",
                tickets.size(), t_mm / (double) tickets.size(), t_dir / (double) tickets.size(),
                t_issue / (double) tickets.size(), direct.io_report().c_str());
    std::printf("ple_reader real-table check: %s\n", g_fail ? "FAILED" : "OK (bit-identical)");
    return g_fail ? 1 : 0;
}

// A Q8_0 PLE row (5 blocks of fp16 scale + 32 int8) decoded by the shared dequantizer against a plain
// reference, on random rows with random scales.
int q8_decode_check() {
    std::mt19937 rng(11);
    int bad = 0;
    for (int t = 0; t < 2000; ++t) {
        uint8_t row[k::PLE_ROW_BYTES_Q8_0];
        for (auto& b : row) b = (uint8_t) rng();
        for (int b = 0; b < k::PLE_HEAD_DIM / 32; ++b) {   // finite scales only
            const uint16_t d = (uint16_t) (0x2400 + (rng() % 0x1800));
            std::memcpy(row + b * 34, &d, 2);
        }
        float got[k::PLE_HEAD_DIM];
        for (int b = 0; b < k::PLE_HEAD_DIM / 32; ++b) basalt::dequantize_q8_0(row + b * 34, got + b * 32);
        for (int i = 0; i < k::PLE_HEAD_DIM; ++i) {
            uint16_t h;
            std::memcpy(&h, row + (i / 32) * 34, 2);
            const int e = (h >> 10) & 31, m = h & 1023;
            const float d = (e == 0 ? std::ldexp((float) m, -24) : std::ldexp((float) (m + 1024), e - 25)) *
                            ((h & 0x8000) ? -1.0f : 1.0f);
            const float want = d * (float) (int8_t) row[(i / 32) * 34 + 2 + i % 32];
            if (got[i] != want) ++bad;
        }
    }
    std::printf("Q8_0 PLE row decode: %s\n", bad ? "FAILED" : "OK");
    return bad ? 1 : 0;
}

// A Q5_1 PLE row (5 blocks of {fp16 d, fp16 m, 4-byte qh, 16-byte qs}) decoded by the shared dequantizer against
// a plain reference that assembles each code and the min term by hand, on random rows with finite d and m.
// The code is 0..31 (no -16 offset) and the value is d * code + m; qh[j]'s bits are the high bits of element j and
// element j+16, the split-half nibble layout.
int q5_1_decode_check() {
    std::mt19937 rng(13);
    int bad = 0;
    for (int t = 0; t < 2000; ++t) {
        uint8_t row[k::PLE_ROW_BYTES_Q5_1];
        for (auto& b : row) b = (uint8_t) rng();
        for (int b = 0; b < k::PLE_HEAD_DIM / 32; ++b) {   // finite scales and mins only
            const uint16_t d = (uint16_t) (0x2400 + (rng() % 0x1800));
            const uint16_t m = (uint16_t) (0x2400 + (rng() % 0x1800));
            std::memcpy(row + b * 24, &d, 2);
            std::memcpy(row + b * 24 + 2, &m, 2);
        }
        float got[k::PLE_HEAD_DIM];
        for (int b = 0; b < k::PLE_HEAD_DIM / 32; ++b) basalt::dequantize_q5_1(row + b * 24, got + b * 32);
        for (int i = 0; i < k::PLE_HEAD_DIM; ++i) {
            const uint8_t* blk = row + (i / 32) * 24;
            uint16_t hd, hm;
            std::memcpy(&hd, blk, 2);
            std::memcpy(&hm, blk + 2, 2);
            const int e = (hd >> 10) & 31, man = hd & 1023;
            const float d = (e == 0 ? std::ldexp((float) man, -24) : std::ldexp((float) (man + 1024), e - 25)) *
                            ((hd & 0x8000) ? -1.0f : 1.0f);
            const int em = (hm >> 10) & 31, mm = hm & 1023;
            const float m = (em == 0 ? std::ldexp((float) mm, -24) : std::ldexp((float) (mm + 1024), em - 25)) *
                            ((hm & 0x8000) ? -1.0f : 1.0f);
            const int j = i % 32;
            const uint8_t* qh = blk + 4;
            const uint8_t* qs = blk + 8;
            const uint32_t h = (uint32_t) qh[0] | ((uint32_t) qh[1] << 8) | ((uint32_t) qh[2] << 16) |
                               ((uint32_t) qh[3] << 24);
            const int hi = j < 16 ? (int) (qs[j] & 0x0F) | (int) (((h >> j) & 1u) << 4)
                                  : (int) (qs[j - 16] >> 4) | (int) (((h >> j) & 1u) << 4);
            const float want = (float) hi * d + m;
            if (got[i] != want) ++bad;
        }
    }
    std::printf("Q5_1 PLE row decode: %s\n", bad ? "FAILED" : "OK");
    return bad ? 1 : 0;
}

// A Q4_1 PLE row (5 blocks of {fp16 d, fp16 m, 16-byte qs}) decoded by the shared dequantizer against
// a plain reference that assembles each nibble and the min term by hand, on random rows with finite d and m.
int q4_1_decode_check() {
    std::mt19937 rng(17);
    int bad = 0;
    for (int t = 0; t < 2000; ++t) {
        uint8_t row[k::PLE_ROW_BYTES_Q4_1];
        for (auto& b : row) b = (uint8_t) rng();
        for (int b = 0; b < k::PLE_HEAD_DIM / 32; ++b) {
            const uint16_t d = (uint16_t) (0x2400 + (rng() % 0x1800));
            const uint16_t m = (uint16_t) (0x2400 + (rng() % 0x1800));
            std::memcpy(row + b * 20, &d, 2);
            std::memcpy(row + b * 20 + 2, &m, 2);
        }
        float got[k::PLE_HEAD_DIM];
        for (int b = 0; b < k::PLE_HEAD_DIM / 32; ++b) basalt::dequantize_q4_1(row + b * 20, got + b * 32);
        for (int i = 0; i < k::PLE_HEAD_DIM; ++i) {
            const uint8_t* blk = row + (i / 32) * 20;
            uint16_t hd, hm;
            std::memcpy(&hd, blk, 2);
            std::memcpy(&hm, blk + 2, 2);
            const int e = (hd >> 10) & 31, man = hd & 1023;
            const float d = (e == 0 ? std::ldexp((float) man, -24) : std::ldexp((float) (man + 1024), e - 25)) *
                            ((hd & 0x8000) ? -1.0f : 1.0f);
            const int em = (hm >> 10) & 31, mm = hm & 1023;
            const float m = (em == 0 ? std::ldexp((float) mm, -24) : std::ldexp((float) (mm + 1024), em - 25)) *
                            ((hm & 0x8000) ? -1.0f : 1.0f);
            const int j = i % 32;
            const uint8_t* qs = blk + 4;
            const int code = j < 16 ? (int) (qs[j] & 0x0F) : (int) (qs[j - 16] >> 4);
            const float want = (float) code * d + m;
            if (got[i] != want) ++bad;
        }
    }
    std::printf("Q4_1 PLE row decode: %s\n", bad ? "FAILED" : "OK");
    return bad ? 1 : 0;
}

template <class T> void put(std::vector<uint8_t>& b, T v) {
    const auto n = b.size();
    b.resize(n + sizeof(T));
    std::memcpy(b.data() + n, &v, sizeof(T));
}

// A BF16 PLE row (PLE_HEAD_DIM 16-bit values) decoded the way PleTable does - the bits shifted into an
// f32 - against a reference that reads the sign, exponent and mantissa fields and builds the value.
// BF16 is the high half of f32, so every pattern must match exactly, infinities and NaNs included.
int bf16_decode_check() {
    std::mt19937 rng(29);
    int bad = 0;
    for (int t = 0; t < 2000; ++t) {
        uint16_t row[k::PLE_HEAD_DIM];
        for (auto& v : row) v = (uint16_t) rng();
        for (int i = 0; i < k::PLE_HEAD_DIM; ++i) {
            const uint32_t w = (uint32_t) row[i] << 16;
            float got;
            std::memcpy(&got, &w, 4);
            const int e = (row[i] >> 7) & 255, m = row[i] & 127;
            const float sign = (row[i] & 0x8000) ? -1.0f : 1.0f;
            if (e == 255) {                       // no mantissa is an infinity, any mantissa is a NaN
                if (m == 0 ? !std::isinf(got) : !std::isnan(got)) ++bad;
                continue;
            }
            const float want = sign * (e == 0 ? std::ldexp((float) m, -133)
                                              : std::ldexp((float) (m + 128), e - 134));
            if (got != want) ++bad;
        }
    }
    std::printf("BF16 PLE row decode: %s\n", bad ? "FAILED" : "OK");
    return bad ? 1 : 0;
}

// A one-tensor GGUF holding the n-gram table as N Q8_0 rows of random values.
void write_q8_table(const std::string& path, uint32_t N, std::mt19937& rng) {
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u);   // "GGUF"
    put<uint32_t>(b, 3);
    put<uint64_t>(b, 1);             // tensors
    put<uint64_t>(b, 0);             // metadata
    const std::string name = "per_layer_token_embd.weight";
    put<uint64_t>(b, name.size());
    b.insert(b.end(), name.begin(), name.end());
    put<uint32_t>(b, 2);
    put<uint64_t>(b, k::PLE_HEAD_DIM);
    put<uint64_t>(b, N);
    put<uint32_t>(b, 8);             // Q8_0
    put<uint64_t>(b, 0);
    b.resize((b.size() + 31) / 32 * 32);
    for (uint32_t r = 0; r < N; ++r)
        for (int blk = 0; blk < k::PLE_HEAD_DIM / 32; ++blk) {
            put<uint16_t>(b, (uint16_t) (0x2800 + rng() % 0x800));   // a finite scale
            for (int i = 0; i < 32; ++i) put<uint8_t>(b, (uint8_t) rng());
        }
    std::ofstream(path, std::ios::binary).write((const char*) b.data(), (std::streamsize) b.size());
}

// PleTable::warm_rows on a synthetic one-tensor GGUF (Q8_0 rows): rows read ahead come back byte-identical to the
// mapped table's, are served from the row cache (a read held back by injected delay is not waited for), and in
// Mmap mode the call does nothing.
int warm_rows_check(const std::string& dir) {
    constexpr uint32_t N = 20000;
    const std::string path = dir + "/ple_warm_rows_selftest.gguf";
    std::mt19937 rng(5);
    write_q8_table(path, N, rng);
    std::string err;
    k::PleTable mm, direct;
    k::PleIoOptions mo, dopt;
    mo.mode = k::PleIo::Mmap;
    dopt.cache_rows = 1u << 16;
    CHECK(mm.open(path, err, mo), "mmap open: %s", err.c_str());
    CHECK(direct.open(path, err, dopt), "direct open: %s", err.c_str());
    constexpr size_t T = 64;
    std::vector<uint32_t> warmed(T * k::PLE_N_HEADS), cold(T * k::PLE_N_HEADS);
    for (auto& r : warmed) r = rng() % (N / 2);
    for (auto& r : cold) r = N / 2 + rng() % (N / 2);
    std::vector<float> want(T * k::NG_N_EMBD), got(T * k::NG_N_EMBD);
    CHECK(direct.cache_rows() == dopt.cache_rows && mm.cache_rows() == 0, "cache_rows: %llu / %llu",
          (unsigned long long) direct.cache_rows(), (unsigned long long) mm.cache_rows());
    CHECK(mm.warm_rows(warmed.data(), T, err), "mmap warm_rows: %s", err.c_str());   // no-op
    CHECK(mm.gather_rows(warmed.data(), T, want.data(), err), "mmap gather: %s", err.c_str());
    CHECK(direct.warm_rows(warmed.data(), T, err), "warm_rows: %s", err.c_str());
    direct.set_injected_delay_us(100000);
    double t0 = now_us();
    CHECK(direct.gather_rows(warmed.data(), T, got.data(), err), "warmed gather: %s", err.c_str());
    const double t_warm = now_us() - t0;
    CHECK(!std::memcmp(want.data(), got.data(), want.size() * sizeof(float)), "warmed rows differ from the mapped table's");
    CHECK(t_warm < 50000, "warmed rows were not served from the cache (%.0f us)", t_warm);
    t0 = now_us();
    CHECK(direct.gather_rows(cold.data(), T, got.data(), err), "cold gather: %s", err.c_str());
    CHECK(now_us() - t0 >= 100000, "unwarmed rows were not read (%.0f us)", now_us() - t0);
    CHECK(mm.gather_rows(cold.data(), T, want.data(), err), "mmap gather: %s", err.c_str());
    CHECK(!std::memcmp(want.data(), got.data(), want.size() * sizeof(float)), "cold rows differ from the mapped table's");
    // Mapped single-token prefetch_rows, issue + collect, gather, and out-of-range safety match Direct bit for bit.
    direct.set_injected_delay_us(0);
    uint32_t tok_rows[k::PLE_N_HEADS];
    for (int h = 0; h < k::PLE_N_HEADS; ++h) tok_rows[h] = h == 15 ? N + 99u : (uint32_t) (rng() % N);
    mm.prefetch_rows(tok_rows);
    std::vector<float> mm_one(k::NG_N_EMBD, -1.f), mm_gath(k::NG_N_EMBD, -2.f), dir_one(k::NG_N_EMBD, -3.f);
    CHECK(mm.issue(tok_rows) && mm.collect(mm_one.data(), err), "mmap issue/collect: %s", err.c_str());
    mm.gather(tok_rows, mm_gath.data());
    CHECK(direct.issue(tok_rows), "direct issue");
    uint32_t bogus[k::PLE_N_HEADS] = {};
    CHECK(!direct.issue(bogus), "second direct issue while pending must fail");
    CHECK(direct.collect(dir_one.data(), err), "direct collect after rejected second issue: %s", err.c_str());
    CHECK(!std::memcmp(mm_one.data(), dir_one.data(), mm_one.size() * sizeof(float)), "mmap issue/collect differs from direct");
    CHECK(!std::memcmp(mm_gath.data(), dir_one.data(), mm_gath.size() * sizeof(float)), "mmap gather differs from direct");
    mm.close();
    direct.close();
    std::filesystem::remove(path);
    std::printf("PleTable::warm_rows: %s\n", g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}

// PleTable::prefetch_batch (a window's tokens as one reader request) on the synthetic table: gather_batch of the
// window returns the mapped table's values whether the ring was empty, started with the window's tokens (prefetched
// one by one, as drafted), held other tokens, held more tokens than the window, or the window is longer than the
// ring; and the same beside a thread reading prompt chunks through gather_rows.
int window_prefetch_check(const std::string& dir) {
    constexpr uint32_t N = 50000;
    const std::string path = dir + "/ple_window_prefetch_selftest.gguf";
    std::mt19937 rng(9);
    write_q8_table(path, N, rng);
    const int fail0 = g_fail;
    std::string err;
    k::PleTable mm;
    k::PleIoOptions mo;
    mo.mode = k::PleIo::Mmap;
    CHECK(mm.open(path, err, mo), "mmap open: %s", err.c_str());
    auto rows_of = [&](size_t T) {
        std::vector<uint32_t> r(T * k::PLE_N_HEADS);
        for (auto& x : r) x = (rng() & 127) == 0 ? N + rng() % 9 : (uint32_t) (rng() % N);
        return r;
    };
    auto same = [&](const std::vector<uint32_t>& rows, size_t T, const std::vector<float>& got, const char* what) {
        std::vector<float> want(T * k::NG_N_EMBD);
        std::string e;
        CHECK(mm.gather_rows(rows.data(), T, want.data(), e), "mmap gather: %s", e.c_str());
        CHECK(!std::memcmp(want.data(), got.data(), T * k::NG_N_EMBD * sizeof(float)), "%s (T=%zu) differs from the mapped table",
              what, T);
    };
    for (uint64_t cache : {0ull, 1ull << 16}) {
        k::PleTable direct;
        k::PleIoOptions dopt;
        dopt.cache_rows = cache;
        CHECK(direct.open(path, err, dopt), "direct open: %s", err.c_str());
        for (const int tokens : {1, 2, 3, 7, 16, 40, 64}) {
            const size_t T = (size_t) tokens;
            std::vector<float> got(T * k::NG_N_EMBD);
            // the ring empty
            std::vector<uint32_t> rows = rows_of(T);
            direct.prefetch_batch(rows.data(), T);
            CHECK(direct.gather_batch(rows.data(), T, got.data(), err), "gather_batch: %s", err.c_str());
            same(rows, T, got, "window");
            // A block draft starts only the anchor. Verify can extend it or arrive with different history.
            for (bool changed : {false, true}) {
                rows = rows_of(T);
                direct.prefetch_batch(rows.data(), 1);
                if (changed) {
                    auto& last = rows[k::PLE_N_HEADS - 1];
                    last = (last + 1) % N;
                }
                direct.prefetch_batch(rows.data(), T);
                CHECK(direct.gather_batch(rows.data(), T, got.data(), err), "anchor gather: %s", err.c_str());
                same(rows, T, got, changed ? "changed anchor" : "window after anchor");
            }
            // the first tokens already prefetched one by one
            rows = rows_of(T);
            const size_t pre = (T + 1) / 2;
            for (size_t t = 0; t < pre; ++t) direct.prefetch_rows(rows.data() + t * k::PLE_N_HEADS);
            direct.prefetch_batch(rows.data(), T);
            CHECK(direct.gather_batch(rows.data(), T, got.data(), err), "gather_batch: %s", err.c_str());
            same(rows, T, got, "window after drafted tokens");
            // other tokens in the ring
            rows = rows_of(T);
            const std::vector<uint32_t> other = rows_of(2);
            direct.prefetch_rows(other.data());
            direct.prefetch_rows(other.data() + k::PLE_N_HEADS);
            direct.prefetch_batch(rows.data(), T);
            CHECK(direct.gather_batch(rows.data(), T, got.data(), err), "gather_batch: %s", err.c_str());
            same(rows, T, got, "window after other tokens");
            // a window shorter than what was prefetched
            if (T > 1) {
                rows = rows_of(T);
                direct.prefetch_batch(rows.data(), T);
                CHECK(direct.gather_batch(rows.data(), T - 1, got.data(), err), "gather_batch: %s", err.c_str());
                same(rows, T - 1, got, "shorter window");
            }
            // tokens prefetched one by one only
            rows = rows_of(T);
            for (size_t t = 0; t < std::min<size_t>(T, 16); ++t) direct.prefetch_rows(rows.data() + t * k::PLE_N_HEADS);
            CHECK(direct.gather_batch(rows.data(), T, got.data(), err), "gather_batch: %s", err.c_str());
            same(rows, T, got, "window of single-token prefetches");
        }
        {   // other tokens' reads still outstanding: the window's prefetch returns without waiting for them
            const std::vector<uint32_t> other = rows_of(3), rows = rows_of(4);
            std::vector<float> got(4 * k::NG_N_EMBD);
            direct.set_injected_delay_us(200000);
            for (size_t t = 0; t < 3; ++t) direct.prefetch_rows(other.data() + t * k::PLE_N_HEADS);
            const double t0 = now_us();
            direct.prefetch_batch(rows.data(), 4);
            const double t_hint = now_us() - t0;
            CHECK(t_hint < 50000, "prefetch_batch waited %.0f us for other tokens' reads", t_hint);
            CHECK(direct.gather_batch(rows.data(), 4, got.data(), err), "gather_batch: %s", err.c_str());
            direct.set_injected_delay_us(0);
            same(rows, 4, got, "window after other tokens' outstanding reads");
            // a partial match ([A, B] prefetched, window [A, C]) is not drained by the hint either
            std::vector<uint32_t> ac = rows_of(2);
            const std::vector<uint32_t> b = rows_of(1);
            direct.set_injected_delay_us(200000);
            direct.prefetch_rows(ac.data());
            direct.prefetch_rows(b.data());
            const double t1 = now_us();
            direct.prefetch_batch(ac.data(), 2);
            CHECK(now_us() - t1 < 50000, "prefetch_batch waited %.0f us on a partial match", now_us() - t1);
            std::vector<float> got2(2 * k::NG_N_EMBD);
            CHECK(direct.gather_batch(ac.data(), 2, got2.data(), err), "gather_batch: %s", err.c_str());
            direct.set_injected_delay_us(0);
            same(ac, 2, got2, "window after a partial match");
        }
        {   // longer than the ring: read by gather_batch itself
            const size_t T = 65;
            const std::vector<uint32_t> rows = rows_of(T);
            std::vector<float> got(T * k::NG_N_EMBD);
            direct.prefetch_batch(rows.data(), T);
            CHECK(direct.gather_batch(rows.data(), T, got.data(), err), "gather_batch: %s", err.c_str());
            same(rows, T, got, "window longer than the ring");
        }
        {   // a decode thread beside a prompt thread
            std::atomic<bool> stop{false};
            std::atomic<uint64_t> n_dec{0}, n_pre{0};
            std::mutex ref_mu;   // the mapped table's gather is not used concurrently
            auto same_locked = [&](const std::vector<uint32_t>& rows, size_t T, const std::vector<float>& got, const char* what) {
                std::lock_guard<std::mutex> lk(ref_mu);
                same(rows, T, got, what);
            };
            std::thread dec([&] {
                std::mt19937_64 r(3);
                while (!stop.load()) {
                    const size_t T = 1 + r() % 12;
                    std::vector<uint32_t> rows(T * k::PLE_N_HEADS);
                    for (auto& x : rows) x = (uint32_t) (r() % N);
                    std::vector<float> got(T * k::NG_N_EMBD);
                    std::string e;
                    direct.prefetch_batch(rows.data(), T);
                    if (!direct.gather_batch(rows.data(), T, got.data(), e)) { CHECK(false, "decode: %s", e.c_str()); break; }
                    same_locked(rows, T, got, "decode beside a prompt");
                    ++n_dec;
                }
            });
            std::thread pre([&] {
                std::mt19937_64 r(4);
                while (!stop.load()) {
                    const size_t T = 32 + r() % 96;
                    std::vector<uint32_t> rows(T * k::PLE_N_HEADS);
                    for (auto& x : rows) x = (uint32_t) (r() % N);
                    std::vector<float> got(T * k::NG_N_EMBD);
                    std::string e;
                    if (!direct.gather_rows(rows.data(), T, got.data(), e)) { CHECK(false, "prompt: %s", e.c_str()); break; }
                    same_locked(rows, T, got, "prompt beside a decode");
                    ++n_pre;
                }
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(700));
            stop.store(true);
            dec.join();
            pre.join();
            CHECK(n_dec.load() > 0 && n_pre.load() > 0, "decode %llu, prompt %llu gathers", (unsigned long long) n_dec.load(),
                  (unsigned long long) n_pre.load());
        }
        direct.close();
    }
    mm.close();
    std::filesystem::remove(path);
    std::printf("PleTable::prefetch_batch: %s\n", g_fail != fail0 ? "FAILED" : "OK");
    return g_fail != fail0 ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string gguf, dir = std::filesystem::temp_directory_path().string(), tokens;
    int rows = 20000;
    uint32_t inflight = 64;
    bool direct_first = false;
    bool direct_only = false;
    bool self = false;
    double stress_secs = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--selftest") self = true;
        else if (a == "--dir" && i + 1 < argc) dir = argv[++i];
        else if (a == "--gguf" && i + 1 < argc) gguf = argv[++i];
        else if (a == "--rows" && i + 1 < argc) rows = std::atoi(argv[++i]);
        else if (a == "--tokens" && i + 1 < argc) tokens = argv[++i];
        else if (a == "--inflight" && i + 1 < argc) inflight = (uint32_t) std::atoi(argv[++i]);
        else if (a == "--direct-first") direct_first = true;
        else if (a == "--direct-only") direct_only = true;
        else if (a == "--stress" && i + 1 < argc) stress_secs = std::atof(argv[++i]);
        else { std::fprintf(stderr, "usage: ple_reader_test --selftest [--dir D] | --gguf SHARD2 [--rows N] [--tokens F] [--stress SECS]\n"); return 2; }
    }
    if (self) {
        // ng::ROW_BYTES (90, IQ4_NL, production default), 100 (Q4_1), 110 (Q5_0), 120 (Q5_1), 170 (Q8_0), 320 (BF16) and 176
        // (a Q5_K deepseek41 Engram row) through the same generic row_bytes path -- see the comment on selftest().
        const int r90 = selftest(dir, ng::ROW_BYTES);
        const int r100 = selftest(dir, k::PLE_ROW_BYTES_Q4_1);
        const int r110 = selftest(dir, k::PLE_ROW_BYTES_Q5_0);
        const int r120 = selftest(dir, k::PLE_ROW_BYTES_Q5_1);
        const int r170 = selftest(dir, k::PLE_ROW_BYTES_Q8_0);
        const int r320 = selftest(dir, k::PLE_ROW_BYTES_BF16);
        const int r176 = selftest(dir, 176);
        const int q8 = q8_decode_check();
        const int q4_1 = q4_1_decode_check();
        const int q5_1 = q5_1_decode_check();
        const int bf16 = bf16_decode_check();
        const int warm = warm_rows_check(dir);
        const int window = window_prefetch_check(dir);
        return r90 != 0 ? r90 : r100 != 0 ? r100 : r110 != 0 ? r110 : r120 != 0 ? r120 : r170 != 0 ? r170 : r320 != 0 ? r320
               : r176 != 0 ? r176 : q8 != 0 ? q8 : q4_1 != 0 ? q4_1 : q5_1 != 0 ? q5_1 : bf16 != 0 ? bf16 : warm != 0 ? warm : window;
    }
    if (!gguf.empty()) return real(gguf, rows, tokens, inflight, direct_first, direct_only, stress_secs);
    std::fprintf(stderr, "nothing to do\n");
    return 2;
}
