#include "models/deepseek41/router_trace.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

struct Header {
    char magic[8];
    uint32_t version, record_bytes;
    int32_t layers, experts, layer_lo, context_dimensions;
    uint64_t max_records, header_bytes;
};
struct Record {
    uint64_t sequence;
    int64_t position;
    uint64_t window_ns, ready_ns;
    int32_t layer;
    uint32_t rows, flags, reserved;
};
static_assert(sizeof(Header) == 48 && sizeof(Record) == 48);

}  // namespace

int main() {
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/router_score_trace_test.bin";
    basalt::models::deepseek41::RouterScoreTrace trace;
    std::string err;
    check(trace.open(path, 2, 4, 0, 2, err), "trace opens");
    const float logits[4] = {1, 2, 3, 4};
    const float bias[4] = {.5f, 1.5f, 2.5f, 3.5f};
    trace.mark_window();
    check(trace.write(0, 5, 1, logits, bias, err), "first layer writes");
    trace.mark_window();
    check(trace.write(1, 5, 2, logits, bias, err) && trace.records() == 1, "multi-row prefill is skipped");
    check(trace.write(1, 5, 1, logits, bias, err), "second scalar layer writes");
    check(trace.write(1, 6, 1, logits, bias, err), "the record cap stops later writes");
    check(trace.capped() && trace.records() == 2, "bounded record count");
    trace.close();
    std::ifstream f(path, std::ios::binary);
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(f)), {});
    check(raw.size() == 48 + 2 * (48 + 2 * 4 * sizeof(float)), "exact binary file size");
    Header h{};
    std::memcpy(&h, raw.data(), sizeof h);
    check(std::memcmp(h.magic, "BSROUT01", 8) == 0 && h.version == 1, "magic and version");
    check(h.layers == 2 && h.experts == 4 && h.record_bytes == 80, "geometry and record size");
    for (size_t i = 0; i < 2; ++i) {
        Record r{};
        std::memcpy(&r, raw.data() + 48 + i * 80, sizeof r);
        check(r.sequence == i && r.position == 5 && r.layer == (int) i, "record identity and ordering");
        check(r.window_ns <= r.ready_ns, "window precedes ready");
        check(r.rows == 1, "scalar row count");
        float value = 0;
        std::memcpy(&value, raw.data() + 48 + i * 80 + 48 + 3 * sizeof(float), sizeof value);
        check(value == 4.0f, "raw logits are intact");
        std::memcpy(&value, raw.data() + 48 + i * 80 + 48 + 7 * sizeof(float), sizeof value);
        check(value == 3.5f, "selection bias is intact");
    }
    basalt::models::deepseek41::RouterInputProjection projection;
    check(projection.open(5120, 16, err), "real-geometry projection opens");
    std::vector<float> input(5120), projected(16), repeated(16);
    for (size_t i = 0; i < input.size(); ++i) input[i] = .05f * std::sin((float) i * .17f);
    projection.project(input.data(), projected.data());
    projection.project(input.data(), repeated.data());
    check(projected == repeated, "projection is deterministic");
    double max_error = 0;
    std::vector<float> ordered(16);
    for (int d = 0; d < 16; ++d) {
        double sum = 0;
        float ordered_sum = 0;
        for (size_t i = 0; i < input.size(); ++i) {
            uint64_t x = projection.seed() + (uint64_t) (d + 1) * 0x9e3779b97f4a7c15ull + (i + 1) * 0xbf58476d1ce4e5b9ull;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
            x ^= x >> 31;
            const float sign = (x & 1) ? 1.0f : -1.0f;
            sum += (double) input[i] * sign;
            ordered_sum += input[i] * sign;
        }
        ordered[(size_t) d] = ordered_sum * (1.0f / std::sqrt((float) input.size()));
        const double reference = sum / std::sqrt((double) input.size());
        max_error = std::max(max_error, std::abs(reference - projected[(size_t) d]));
    }
    check(std::memcmp(projected.data(), ordered.data(), ordered.size() * sizeof(float)) == 0,
          "input-major projection preserves the original float accumulation bitwise");
    check(max_error < 3e-6, "projection agrees with the double-precision reference");
    const auto started = std::chrono::steady_clock::now();
    constexpr int repetitions = 32;
    for (int i = 0; i < repetitions; ++i) projection.project(input.data(), repeated.data());
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - started).count() / repetitions;
    const double bytes = input.size() * (1 + ordered.size()) * sizeof(float);
    check(!projection.open(5120, 65, err), "projection dimension cap is enforced");
    const std::string context_path = std::string(BASALT_TEST_TMPDIR) + "/router_context_trace_test.bin";
    check(trace.open(context_path, 2, 4, 0, 2, err, 16), "versioned context trace opens");
    check(!trace.write(0, 5, 1, logits, bias, err), "context cannot be omitted");
    check(trace.write(0, 5, 1, logits, bias, err, projected.data()), "projected context writes");
    trace.close();
    std::ifstream cf(context_path, std::ios::binary);
    std::vector<uint8_t> craw((std::istreambuf_iterator<char>(cf)), {});
    check(craw.size() == 48 + 48 + (2 * 4 + 16) * sizeof(float), "bounded versioned trace size");
    Header ch{};
    std::memcpy(&ch, craw.data(), sizeof ch);
    check(ch.version == 2 && ch.context_dimensions == 16, "context dimensions are explicit");
    float context_value = 0;
    std::memcpy(&context_value, craw.data() + 48 + 48 + 8 * sizeof(float), sizeof context_value);
    check(context_value == projected[0], "projected values are intact");
    std::printf("router_input_projection: double-reference max abs %.9g; %.3f us/call, %.2f GB/s input+weights\n",
                max_error, us, bytes / us / 1000.0);
    check(!trace.open(path, 2, 0, 0, 2, err), "invalid geometry is refused");
    const std::string utf8_path = std::string(BASALT_TEST_TMPDIR) + "/router_score_\xc5\xbe\xc5\x99.bin";
    check(trace.open(utf8_path, 1, 4, 0, 1, err), "UTF-8 trace path opens");
    trace.close();
    const std::filesystem::path utf8_fs(std::u8string(utf8_path.begin(), utf8_path.end()));
    check(std::filesystem::exists(utf8_fs), "UTF-8 trace file exists");
    std::filesystem::remove(utf8_fs);
    std::remove(path.c_str());
    std::remove(context_path.c_str());
    if (failures == 0) std::puts("router_score_trace_test: OK");
    return failures != 0;
}
