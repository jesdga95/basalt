// tests/ngram/ple_reader_concurrency_test.cpp - CPU test for PleReader's direct mode under concurrent callers:
// several threads issue and collect window-shaped and prompt-shaped tickets while the worker submits and reaps
// reads (with the keep-alive and injected delays mixed in). Every row must equal its single-row read and the
// table's own bytes, every ticket must be collected exactly once, and closing with tickets in flight must return.
#include "basalt/ngram/ple_reader.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace ng = basalt::ngram;

namespace {

int g_fail = 0;
std::mutex g_fail_mu;
#define CHECK(c, ...)                                                     \
    do {                                                                  \
        if (!(c)) {                                                       \
            std::lock_guard<std::mutex> g_lk(g_fail_mu);                  \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);     \
            std::fprintf(stderr, __VA_ARGS__);                            \
            std::fprintf(stderr, "\n");                                   \
            ++g_fail;                                                     \
        }                                                                 \
    } while (0)

constexpr uint64_t kHeader = 192;   // misaligned offset so rows straddle 4 KiB pages
constexpr uint32_t kRows = 300000;
constexpr int kHeads = 16;
constexpr int kMinTickets = 8;   // per hammer thread, whatever the host's scheduling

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

bool rows_match(const std::vector<uint32_t>& rows, const uint8_t* got, uint32_t rb, const char* what) {
    std::vector<uint8_t> want(rb);
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i] >= kRows) std::memset(want.data(), 0, rb);
        else expected_row(rows[i], rb, want.data());
        if (std::memcmp(want.data(), got + i * rb, rb) != 0) {
            CHECK(false, "%s: row %u (index %zu) differs", what, rows[i], i);
            return false;
        }
    }
    return true;
}

struct Pending {
    ng::PleReader::Ticket t;
    std::vector<uint32_t> rows;
    std::vector<uint8_t> out;
};

// A window's tokens (16 rows each), a few neighbours and duplicates, and now and then an out-of-range row.
std::vector<uint32_t> window_rows(std::mt19937_64& rng, size_t tokens) {
    std::vector<uint32_t> rows(tokens * kHeads);
    for (auto& r : rows) {
        const uint64_t x = rng();
        r = (x & 63) == 0 ? kRows + (uint32_t) (x >> 40) % 7 : (uint32_t) ((x >> 8) % kRows);
    }
    if (rows.size() > 3) rows[rows.size() - 1] = rows[0];
    return rows;
}

// Threads that each keep up to three tickets in flight and collect them in a random order, for `secs` and at least
// kMinTickets tickets each: a thread the host starts after `secs` still issues its share, so every call reads, and
// a later call's thread `w` (the same seed) asks again for the rows an earlier one cached. Returns the number of
// tickets collected; `ids` receives every ticket id seen, so a duplicate shows.
uint64_t hammer(ng::PleReader& rd, uint32_t rb, int threads, double secs, std::set<uint32_t>& ids, const char* what) {
    std::atomic<bool> stop{secs <= 0};   // 0 s: the timer has ended before any thread runs
    std::atomic<uint64_t> issued{0}, collected{0};
    std::mutex ids_mu;
    std::vector<std::thread> ts;
    for (int w = 0; w < threads; ++w) {
        ts.emplace_back([&, w] {
            std::mt19937_64 rng(1000 + (uint64_t) w);
            std::vector<Pending> live;
            std::vector<uint32_t> mine;
            auto collect_one = [&](size_t k) {
                Pending p = std::move(live[k]);
                live.erase(live.begin() + (ptrdiff_t) k);
                std::string err;
                if (!rd.collect(p.t, err)) { CHECK(false, "%s: collect: %s", what, err.c_str()); return; }
                std::string again;
                CHECK(!rd.collect(p.t, again), "%s: ticket %u collected twice", what, p.t.id);
                rows_match(p.rows, p.out.data(), rb, what);
                mine.push_back(p.t.id);
                ++collected;
            };
            for (int k = 0; k < kMinTickets || !stop.load(std::memory_order_relaxed); ++k) {
                Pending p;
                // mostly decode windows (1..8 tokens), sometimes a prompt chunk much larger than the in-flight window
                const size_t tokens = (rng() % 16) == 0 ? 64 + rng() % 128 : 1 + rng() % 8;
                p.rows = window_rows(rng, tokens);
                p.out.assign(p.rows.size() * rb, 0xCC);
                p.t = rd.issue(p.rows.data(), p.rows.size(), p.out.data());
                ++issued;
                live.push_back(std::move(p));
                if (live.size() >= 1 + rng() % 3) collect_one(rng() % live.size());
            }
            while (!live.empty()) collect_one(live.size() - 1);
            std::lock_guard<std::mutex> lk(ids_mu);
            for (uint32_t id : mine) {
                CHECK(ids.insert(id).second, "%s: ticket id %u handed out twice", what, id);
            }
        });
    }
    std::this_thread::sleep_for(std::chrono::duration<double>(secs));
    stop.store(true);
    for (auto& t : ts) t.join();
    CHECK(issued.load() == collected.load(), "%s: %llu tickets issued, %llu collected", what,
          (unsigned long long) issued.load(), (unsigned long long) collected.load());
    return collected.load();
}

int run(const std::filesystem::path& dir, uint32_t rb) {
    const std::filesystem::path path = dir / ("table_" + std::to_string(rb) + ".bin");
    if (!make_table(path, kRows, rb)) { std::fprintf(stderr, "cannot write %s\n", path.string().c_str()); return 2; }
    std::mt19937_64 rng(7);

    // One set. Touch the oldest row, then insert a ninth. Round-robin would evict the row we touched.
    {
        ng::PleReader rd;
        std::string err;
        CHECK(!rd.open(path.string(), kHeader, kRows, 16, UINT64_MAX, err, rb), "oversized cache accepted");
        CHECK(rd.open(path.string(), kHeader, kRows, 16, 8, err, rb), "open: %s", err.c_str());
        auto read = [&](uint32_t row, bool hit) {
            const auto before = rd.snapshot().cache_hits;
            std::vector<uint8_t> out(rb);
            auto ticket = rd.issue(&row, 1, out.data());
            CHECK(rd.collect(ticket, err), "collect: %s", err.c_str());
            rows_match({row}, out.data(), rb, "LRU");
            CHECK(rd.snapshot().cache_hits == before + hit, "unexpected cache status for row %u", row);
        };
        for (uint32_t i = 0; i < 8; ++i) read(i, false);
        read(0, true);
        read(8, false);
        read(0, true);
        read(1, false);
        CHECK(rd.cache_size() == 8, "eviction changed occupancy");
        rd.close();
        CHECK(rd.cache_size() == 0 && rd.cache_capacity() == 0, "close retained cache entries");
    }

    // A window as one request, as one request per token and one per row: the same bytes.
    for (uint64_t cache : {0ull, 1ull << 14}) {
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path.string(), kHeader, kRows, 64, cache, err, rb), "open: %s", err.c_str());
        for (int it = 0; it < 50; ++it) {
            const size_t T = 1 + rng() % 16;
            const std::vector<uint32_t> rows = window_rows(rng, T);
            std::vector<uint8_t> whole(rows.size() * rb, 0x11), per_token(rows.size() * rb, 0x22), per_row(rows.size() * rb, 0x33);
            const auto tw = rd.issue(rows.data(), rows.size(), whole.data());
            std::vector<ng::PleReader::Ticket> tt, tr;
            for (size_t t = 0; t < T; ++t) tt.push_back(rd.issue(rows.data() + t * kHeads, kHeads, per_token.data() + t * kHeads * rb));
            for (size_t i = 0; i < rows.size(); ++i) tr.push_back(rd.issue(&rows[i], 1, per_row.data() + i * rb));
            CHECK(rd.collect(tw, err), "whole: %s", err.c_str());
            for (auto t : tt) CHECK(rd.collect(t, err), "per token: %s", err.c_str());
            for (auto t : tr) CHECK(rd.collect(t, err), "per row: %s", err.c_str());
            rows_match(rows, per_row.data(), rb, "per row");
            CHECK(whole == per_row, "a window read as one request differs from its rows read one by one");
            CHECK(per_token == per_row, "a window read token by token differs from its rows read one by one");
        }
    }

    // Concurrent callers, the worker and the keep-alive; then injected delays below and above the collect spin.
    std::set<uint32_t> ids;
    uint64_t total = 0;
    for (uint32_t inflight : {8u, 256u}) {
        for (uint64_t cache : {0ull, 1ull << 14}) {
            ng::PleReader rd;
            std::string err;
            CHECK(rd.open(path.string(), kHeader, kRows, inflight, cache, err, rb), "open: %s", err.c_str());
            rd.set_keepalive(1.0, 5.0);
            ids.clear();
            total += hammer(rd, rb, 4, 0.0, ids, "timer ended first");
            CHECK(rd.snapshot().reads > 0, "the hammer issued nothing when its timer ended first");
            ids.clear();
            total += hammer(rd, rb, 4, 0.4, ids, "concurrent");
            rd.set_injected_delay_us(300);
            ids.clear();
            total += hammer(rd, rb, 4, 0.3, ids, "delay 0.3 ms");
            rd.set_injected_delay_us(4000);
            ids.clear();
            total += hammer(rd, rb, 3, 0.3, ids, "delay 4 ms");
            rd.set_injected_delay_us(0);
            // the hammer's random rows need not repeat in a short run on a slow host: read one window twice
            if (cache > 0) {
                std::vector<uint32_t> rows(kHeads);
                for (int i = 0; i < kHeads; ++i) rows[i] = 1000u + 7u * (uint32_t) i;
                std::vector<uint8_t> out(rows.size() * rb);
                for (int pass = 0; pass < 2; ++pass) {
                    const auto t = rd.issue(rows.data(), rows.size(), out.data());
                    CHECK(rd.collect(t, err), "repeat window: %s", err.c_str());
                    rows_match(rows, out.data(), rb, "repeat window");
                }
            }
            const ng::ReaderStats s = rd.snapshot();
            CHECK(s.reads > 0, "no SSD read went out");
            if (cache > 0) CHECK(s.cache_hits > 0, "the row cache never hit");
            CHECK(rd.cache_size() <= rd.cache_capacity(), "row cache exceeded its bound");
        }
    }

    // Prompt chunks wide enough to be divided over the reader's lanes, from two threads, with windows between them.
    for (double delay : {0.0, 300.0}) {
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path.string(), kHeader, kRows, 64, 1ull << 20, err, rb), "open: %s", err.c_str());
        rd.set_injected_delay_us(delay);
        std::vector<std::thread> ts;
        for (int w = 0; w < 2; ++w) {
            ts.emplace_back([&, w] {
                std::mt19937_64 mine(50 + (uint64_t) w);
                for (int k = 0; k < 4; ++k) {
                    Pending wide, window;
                    for (Pending* p : {&wide, &window}) {
                        p->rows = window_rows(mine, p == &wide ? 300 + mine() % 900 : 2);
                        p->out.assign(p->rows.size() * rb, 0xCC);
                        p->t = rd.issue(p->rows.data(), p->rows.size(), p->out.data());
                    }
                    std::string e;
                    CHECK(rd.collect(window.t, e), "window beside a wide ticket: %s", e.c_str());
                    rows_match(window.rows, window.out.data(), rb, "window beside a wide ticket");
                    if (k & 1) while (!rd.ready(wide.t)) std::this_thread::yield();
                    CHECK(rd.collect(wide.t, e), "wide: %s", e.c_str());
                    rows_match(wide.rows, wide.out.data(), rb, "wide");
                }
            });
        }
        for (auto& t : ts) t.join();
        // every row a lane read is in the one row cache
        const std::vector<uint32_t> rows = window_rows(rng, 1000);
        std::vector<uint8_t> out(rows.size() * rb);
        for (int pass = 0; pass < 2; ++pass) {
            rd.reset_stats();
            const auto t = rd.issue(rows.data(), rows.size(), out.data());
            CHECK(rd.collect(t, err), "wide twice: %s", err.c_str());
            rows_match(rows, out.data(), rb, "wide twice");
            const ng::ReaderStats s = rd.snapshot();
            CHECK(pass == 0 ? s.reads > 0 : s.reads == 0, "pass %d of a wide ticket went to the SSD %llu times", pass,
                  (unsigned long long) s.reads);
        }
        // a part reads each of its pages once, and every read is counted; the page a row runs on into belongs to the part
        // of the row's first page, so two parts may both read it
        ng::PleReader plain;
        CHECK(plain.open(path.string(), kHeader, kRows, 64, 0, err, rb), "open: %s", err.c_str());
        CHECK(plain.collect(plain.issue(rows.data(), rows.size(), out.data()), err), "counted: %s", err.c_str());
        std::set<std::pair<uint64_t, uint64_t>> pages;   // the part (one of 4), the page
        for (const uint32_t r : rows) {
            if (r >= kRows) continue;
            const uint64_t first = (kHeader + (uint64_t) r * rb) / ng::PAGE;
            pages.insert({first % 4, first});
            pages.insert({first % 4, (kHeader + (uint64_t) r * rb + rb - 1) / ng::PAGE});
        }
        // where the reader cannot open its file again it reads undivided, each page once
        std::set<uint64_t> once;
        for (const auto& p : pages) once.insert(p.second);
        const uint64_t reads = plain.snapshot().reads;
        const bool reopens = std::filesystem::exists("/proc/self/fd");
        CHECK(reads == pages.size() || (!reopens && reads == once.size()), "%llu reads for %zu pages, %zu undivided",
              (unsigned long long) reads, pages.size(), once.size());
        rd.set_injected_delay_us(20000);   // closing with a wide ticket in flight
        const std::vector<uint32_t> last = window_rows(rng, 1500);
        std::vector<uint8_t> left(last.size() * rb);
        rd.issue(last.data(), last.size(), left.data());
        rd.close();
        CHECK(!rd.is_open(), "closed reader reports open");
    }

    // A read that fails in any part of a wide ticket fails the ticket and the reader, until it is opened again; and a
    // file that took the table's name is not read. Neither can be set up where an open file is locked against both.
    for (uint64_t part = 0; part < 4; ++part) {
        const std::filesystem::path cut = dir / "cut.bin";
        std::error_code ec;
        std::filesystem::copy_file(path, cut, std::filesystem::copy_options::overwrite_existing, ec);
        CHECK(!ec, "copy: %s", ec.message().c_str());
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(cut.string(), kHeader, kRows, 64, 0, err, rb), "open: %s", err.c_str());
        {   // the lanes open with the first wide ticket, and not on a file already cut
            const std::vector<uint32_t> first = window_rows(rng, 1000);
            std::vector<uint8_t> o(first.size() * rb);
            CHECK(rd.collect(rd.issue(first.data(), first.size(), o.data()), err), "before the cut: %s", err.c_str());
        }
        const uint64_t end = (3000 + part) * ng::PAGE;   // the page that is gone; its number decides which part reads it
        std::filesystem::resize_file(cut, end, ec);
        if (ec) break;
        const uint32_t inside = (uint32_t) ((end - kHeader) / rb) - 1;
        std::vector<uint32_t> rows(12000);
        for (uint32_t& r : rows) r = (uint32_t) (rng() % inside);
        std::vector<uint8_t> out(rows.size() * rb);
        CHECK(rd.collect(rd.issue(rows.data(), rows.size(), out.data()), err), "wide before the cut: %s", err.c_str());
        rows_match(rows, out.data(), rb, "wide before the cut");
        rows[777] = inside + 3;                          // starts on that page
        CHECK(!rd.collect(rd.issue(rows.data(), rows.size(), out.data()), err), "part %d: a lost page was not reported",
              (int) part);
        CHECK(!rd.collect(rd.issue(rows.data(), 16, out.data()), err), "part %d: the reader went on after it", (int) part);
    }
    {
        const std::filesystem::path held = dir / "held.bin", other = dir / "other.bin";
        std::error_code ec;
        std::filesystem::copy_file(path, held, std::filesystem::copy_options::overwrite_existing, ec);
        CHECK(!ec, "copy: %s", ec.message().c_str());
        {
            std::ofstream f(other, std::ios::binary);
            const std::vector<char> zero((size_t) (kHeader + (uint64_t) kRows * rb), 0);
            f.write(zero.data(), (std::streamsize) zero.size());
        }
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(held.string(), kHeader, kRows, 64, 1ull << 16, err, rb), "open: %s", err.c_str());
        std::filesystem::rename(other, held, ec);
        const std::vector<uint32_t> rows = window_rows(rng, 1000);
        std::vector<uint8_t> out(rows.size() * rb);
        CHECK(rd.collect(rd.issue(rows.data(), rows.size(), out.data()), err), "after the rename: %s", err.c_str());
        rows_match(rows, out.data(), rb, "after the rename");
    }

    // Closing with tickets in flight (reads held back, nobody collecting) returns, and the reader opens again.
    {
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path.string(), kHeader, kRows, 16, 0, err, rb), "open: %s", err.c_str());
        rd.set_keepalive(1.0, 5.0);
        rd.set_injected_delay_us(20000);
        std::vector<Pending> live(6);
        for (auto& p : live) {
            p.rows = window_rows(rng, 1 + rng() % 40);
            p.out.assign(p.rows.size() * rb, 0);
            p.t = rd.issue(p.rows.data(), p.rows.size(), p.out.data());
        }
        const auto t0 = std::chrono::steady_clock::now();
        rd.close();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK(ms < 5000, "close with tickets in flight took %.0f ms", ms);
        CHECK(!rd.is_open(), "closed reader reports open");
        CHECK(rd.open(path.string(), kHeader, kRows, 16, 0, err, rb), "reopen: %s", err.c_str());
        std::vector<uint32_t> rows = window_rows(rng, 4);
        std::vector<uint8_t> out(rows.size() * rb);
        const auto t = rd.issue(rows.data(), rows.size(), out.data());
        CHECK(rd.collect(t, err), "after reopen: %s", err.c_str());
        rows_match(rows, out.data(), rb, "after reopen");
    }
    std::filesystem::remove(path);
    std::printf("ple_reader concurrency (row_bytes=%u): %llu tickets, %s\n", rb, (unsigned long long) total,
                g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}

}  // namespace

int main() {
    const auto tag = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / ("basalt_ple_conc_" + tag);
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        std::fprintf(stderr, "cannot create temp dir %s: %s\n", dir.string().c_str(), ec.message().c_str());
        return 2;
    }
    int rc = run(dir, ng::ROW_BYTES);
    if (rc == 0) rc = run(dir, 176);   // a row size that straddles pages more often
    std::filesystem::remove_all(dir, ec);
    return rc;
}
