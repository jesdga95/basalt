// Scaled E4M3 per-layer embeddings through the mapped and direct readers, without a model or GPU.
#include "../core/gguf_fixture.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/platform/clock.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

namespace {
namespace k = basalt::kernels;
constexpr char key[] = "basalt.ple.scale";
constexpr uint32_t rows = 128;
constexpr uint8_t seed = 7;

// Decode the fields independently. Basalt maps both reserved E4M3 codes to zero.
float reference(uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    if (e == 15 && m == 7) return 0.f;
    const float x = e == 0 ? std::ldexp((float) m, -9) : std::ldexp((float) (8 + m), e - 10);
    return (b & 128) ? -x : x;
}

bool check(const std::string& path, int width, float scale, k::PleIo mode, size_t cache_rows = 0) {
    if (k::PleTable::table_bytes(path) != (uint64_t) rows * (uint64_t) width) {
        std::fprintf(stderr, "F8_E4M3 table_bytes mismatch: got %llu expected %llu\n",
                     (unsigned long long) k::PleTable::table_bytes(path), (unsigned long long) rows * width);
        return false;
    }
    k::PleTable table;
    k::PleIoOptions io;
    io.mode = mode;
    io.cache_rows = cache_rows;
    std::string err;
    if (!table.open(path, err, io) || std::string(table.format()) != "F8_E4M3" ||
        table.rows() != rows || table.head_dim() != width) {
        std::fprintf(stderr, "F8_E4M3 open: %s\n", err.c_str());
        return false;
    }
    k::PleHostView hv{};
    if (table.host_view(hv)) {
        std::fprintf(stderr, "F8_E4M3 host_view unexpectedly succeeded\n");
        return false;
    }
    uint32_t ids[2 * k::PLE_N_HEADS];
    ids[0] = 0;
    for (uint32_t i = 1; i < 2 * k::PLE_N_HEADS; ++i) ids[i] = (rows - 1 - 3 * i);
    std::vector<float> batch(2 * k::PLE_N_HEADS * width);
    if (!table.gather_batch(ids, 2, batch.data(), err)) {
        std::fprintf(stderr, "F8_E4M3 gather: %s\n", err.c_str());
        return false;
    }
    float single[k::PLE_HEAD_DIM];
    for (int pass = 0; pass < (cache_rows > 0 ? 2 : 1); ++pass) {
        for (int i = 0; i < 2 * k::PLE_N_HEADS; ++i) {
            table.read_row(ids[i], single);
            for (int j = 0; j < width; ++j) {
                const uint8_t code = fixture::pattern(seed, ids[i] * width + j);
                const float want = reference(code) * scale;
                if (single[j] != want || batch[i * width + j] != want) {
                    std::fprintf(stderr, "row %u column %d code %u: single %g, batch %g, expected %g\n",
                                 ids[i], j, (unsigned) code, single[j], batch[i * width + j], want);
                    return false;
                }
            }
        }
    }
    // Out-of-range row must decode to all zeros.
    table.read_row(rows, single);
    for (int j = 0; j < width; ++j) {
        if (single[j] != 0.f) {
            std::fprintf(stderr, "out-of-range row %u col %d: got %g expected 0\n", rows, j, single[j]);
            return false;
        }
    }
    return true;
}
}  // namespace

int main() {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto file = std::filesystem::temp_directory_path() / ("ple-f8-" + std::to_string(stamp) + ".gguf");
    int bad = 0;
    for (int width : {128, 160}) {
        const float scale = width == 128 ? 0.375f : 0.00019931793212890625f;
        for (const fixture::Kv& kv : {fixture::f32(key, scale), fixture::f64(key, scale)}) {
            fixture::write(file, {kv}, {{"per_layer_token_embd.weight", {(uint64_t) width, rows}, 44, seed}});
            for (auto mode : {k::PleIo::Mmap, k::PleIo::Direct})
                if (!check(file.string(), width, scale, mode)) ++bad;
            if (!check(file.string(), width, scale, k::PleIo::Direct, 32)) ++bad;
        }
    }
    const std::vector<std::vector<fixture::Kv>> invalid = {
        {}, {fixture::str(key, "1")}, {{key, 7, {}, 1, {}}}, {fixture::f64(key, 0)}, {fixture::f64(key, -1)},
        {fixture::f64(key, std::numeric_limits<double>::quiet_NaN())},
        {fixture::f64(key, std::numeric_limits<double>::infinity())},
        {fixture::f64(key, 1e100)}, {fixture::f64(key, 1e-100)}};
    for (const auto& kv : invalid) {
        fixture::write(file, kv, {{"per_layer_token_embd.weight", {160, rows}, 44, seed}});
        k::PleTable table;
        std::string err;
        if (table.open(file.string(), err) || table.is_open() || err.find(key) == std::string::npos) {
            std::fprintf(stderr, "expected rejection naming %s, got '%s'\n", key, err.c_str());
            ++bad;
        }
    }
    std::filesystem::remove(file);
    std::printf("F8_E4M3 PLE: mapped and direct, widths 128 and 160, %zu invalid scales, %d failures\n",
                invalid.size(), bad);
    return bad ? 1 : 0;
}
