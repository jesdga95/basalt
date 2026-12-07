// The PLE gather pool under concurrent load: eight threads gather through the pool (the ram/locked path,
// n >= 1024 rows) while every gathered element is checked against the table's own single-row oracle
// (read_row).  The pool's claim state is per gather, so a helper that wakes late for an earlier generation
// claims the exhausted earlier job and never touches the earlier gather's stack context; the capture-delay
// seam drives that window open in two timing regimes (short and long), and the cycling token counts mix full
// and partial final chunks.  Both paths
// run the same decoder on the same bytes, so the check is bitwise.  (Host, synthetic, no model.)
#include "basalt/models/qwen4exp/kernels/ngram.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace k = basalt::kernels;

constexpr uint32_t kTypeIQ4_NL = 20;   // the ggml type id this reader names "IQ4_NL"
constexpr uint32_t kRows = 4096;       // 360 KB of rows: a small table with a real header
constexpr int kThreads = 8;
constexpr int kPlainIters = 500;     // per thread, no injected delay
constexpr int kShortIters = 300;     // per thread, short capture delay
constexpr int kLongIters = 300;      // per thread, long capture delay
// Two timing regimes: a short delay (under one gather's caller-only span) makes a captured helper's first
// claim land inside the next generation's claims; a long delay (over it) makes it land after that generation
// is already done.
constexpr double kShortDelayUs = 200;
constexpr double kLongDelayUs = 2000;

// Token counts cycling through full and partial final chunks: 64..200 tokens are 1024..3200 rows, 8..25
// chunks of 128 with last chunks of every remainder.
constexpr int kTokenCounts[] = {64, 65, 100, 160, 167, 200};

template <typename T>
void put(std::vector<uint8_t>& b, T v) {
    const auto* p = (const uint8_t*) &v;
    b.insert(b.end(), p, p + sizeof(T));
}

// The row's bytes are a deterministic function of (row, byte): every row decodes to a row-dependent pattern,
// so a chunk decoded from the wrong rows, or into the wrong output, lands as a mismatch.
uint8_t row_byte(uint32_t row, int i) {
    uint64_t x = (uint64_t) row * 0x9E3779B97F4A7C15ull + (uint64_t) (uint32_t) i * 0xC2B2AE3D27D4EB4Full + 16ull;
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return (uint8_t) x;
}

bool write_gguf(const std::string& path) {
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
    put<uint64_t>(b, kRows);
    put<uint32_t>(b, kTypeIQ4_NL);   // type
    put<uint64_t>(b, 0);             // offset within the data section
    b.resize((b.size() + 31) / 32 * 32);
    for (uint32_t r = 0; r < kRows; ++r)
        for (int i = 0; i < k::PLE_ROW_BYTES; ++i) put<uint8_t>(b, row_byte(r, i));
    std::ofstream out(path, std::ios::binary);
    out.write((const char*) b.data(), (std::streamsize) b.size());
    return out.good();
}

bool same_bits(float a, float b) {
    uint32_t x, y;
    std::memcpy(&x, &a, 4);
    std::memcpy(&y, &b, 4);
    return x == y;
}

struct Counts {
    long long checked = 0;
    int bad = 0;
    int gathers = 0;
    std::string first_error;
};

void worker(int t, int iters, k::PleTable& table, Counts& c) {
    std::string err;
    for (int it = 0; it < iters && c.first_error.empty(); ++it) {
        const uint32_t seed = (uint32_t) t * 1000003u + (uint32_t) it * 2654435761u;
        const int n_tokens = kTokenCounts[it % (int) (sizeof kTokenCounts / sizeof kTokenCounts[0])];
        std::vector<uint32_t> rows((size_t) n_tokens * k::PLE_N_HEADS);
        for (size_t i = 0; i < rows.size(); ++i)
            rows[i] = (seed + (uint32_t) i * 7919u) % (kRows + 40);   // some rows past the table: zeros
        const size_t n = rows.size();
        std::vector<float> out(n * k::PLE_HEAD_DIM), want(out.size());
        for (size_t i = 0; i < n; ++i) table.read_row(rows[i], want.data() + i * k::PLE_HEAD_DIM);
        if (!table.gather_rows(rows.data(), n_tokens, out.data(), err)) {
            c.first_error = "gather_rows: " + err;
            break;
        }
        ++c.gathers;
        for (size_t i = 0; i < n; ++i) {
            const float* got = out.data() + i * k::PLE_HEAD_DIM;
            const float* exp = want.data() + i * k::PLE_HEAD_DIM;
            for (int j = 0; j < k::PLE_HEAD_DIM; ++j) {
                ++c.checked;
                if (!same_bits(got[j], exp[j])) {
                    if (c.bad < 8)
                        std::fprintf(stderr, "thread %d iter %d: row %zu element %d: got %g, want %g\n", t, it, i, j,
                                     (double) got[j], (double) exp[j]);
                    ++c.bad;
                }
            }
        }
    }
}

}  // namespace

int main() {
    const std::string path = (std::filesystem::temp_directory_path() / "ple_gather_pool_test.gguf").string();
    if (!write_gguf(path)) {
        std::fprintf(stderr, "cannot write %s\n", path.c_str());
        return 2;
    }
    std::string err;
    k::PleTable table;
    k::PleIoOptions mo;
    mo.mode = k::PleIo::Mmap;
    mo.lock = true;   // the pool path needs the table in RAM (locked or ram-staged)
    if (!table.open(path, err, mo)) {
        std::fprintf(stderr, "open: %s\n", err.c_str());
        std::filesystem::remove(path);
        return 1;
    }
    if (std::strcmp(table.format(), "IQ4_NL") != 0 || table.rows() != kRows) {
        std::fprintf(stderr, "open gave %s x %llu, expected IQ4_NL x %u\n", table.format(),
                     (unsigned long long) table.rows(), kRows);
        std::filesystem::remove(path);
        return 1;
    }
    if (!table.locked() && !table.ram_staged()) {
        // gather_rows would fall back to its single-threaded loop and the stress would prove nothing about
        // the pool: a skip, not a failure (a low RLIMIT_MEMLOCK need not stop the RAM staging).
        std::fprintf(stderr, "the table is neither locked nor ram-staged: the gather pool would not run\n");
        std::filesystem::remove(path);
        return 77;   // ctest SKIP_RETURN_CODE
    }

    // One pooled gather of the shape the field crash reported (160 tokens = 2560 rows), before any threads:
    // the same gate the stress runs under, checked against the oracle.
    {
        const int n_tokens = 160;
        std::vector<uint32_t> rows((size_t) n_tokens * k::PLE_N_HEADS);
        for (size_t i = 0; i < rows.size(); ++i) rows[i] = (uint32_t) i * 7919u % (kRows + 40);
        std::vector<float> out(rows.size() * k::PLE_HEAD_DIM), want(out.size());
        for (size_t i = 0; i < rows.size(); ++i) table.read_row(rows[i], want.data() + i * k::PLE_HEAD_DIM);
        if (!table.gather_rows(rows.data(), n_tokens, out.data(), err)) {
            std::fprintf(stderr, "single gather: %s\n", err.c_str());
            std::filesystem::remove(path);
            return 1;
        }
        for (size_t i = 0; i < rows.size(); ++i)
            for (int j = 0; j < k::PLE_HEAD_DIM; ++j)
                if (!same_bits(out[i * k::PLE_HEAD_DIM + j], want[i * k::PLE_HEAD_DIM + j])) {
                    std::fprintf(stderr, "single gather: row %zu element %d differs\n", i, j);
                    std::filesystem::remove(path);
                    return 1;
                }
    }

    long long checked = 0;
    int bad = 0;
    int gathers = 0;
    std::string first_error;
    auto stress = [&](double delay, int iters) {
        k::ple_gather_set_capture_delay_us(delay);
        std::vector<std::thread> threads;
        std::vector<Counts> counts(kThreads);
        for (int t = 0; t < kThreads; ++t)
            threads.emplace_back([t, iters, &table, &c = counts[t]] { worker(t, iters, table, c); });
        for (auto& th : threads) th.join();
        k::ple_gather_set_capture_delay_us(0);
        for (int t = 0; t < kThreads; ++t) {
            checked += counts[t].checked;
            bad += counts[t].bad;
            gathers += counts[t].gathers;
            if (counts[t].first_error.empty()) continue;
            if (first_error.empty()) first_error = counts[t].first_error;
        }
    };

    stress(0, kPlainIters);
    stress(kShortDelayUs, kShortIters);
    stress(kLongDelayUs, kLongIters);
    table.close();
    std::filesystem::remove(path);

    std::printf("PLE gather pool stress: %d threads, %d plain + %d short-delay + %d long-delay gathers, "
                "%lld elements checked, %s\n",
                kThreads, kPlainIters * kThreads, kShortIters * kThreads, kLongIters * kThreads, checked,
                bad || !first_error.empty() ? "FAILED" : "OK");
    if (!first_error.empty()) std::fprintf(stderr, "%s\n", first_error.c_str());
    return bad || !first_error.empty() ? 1 : 0;
}
