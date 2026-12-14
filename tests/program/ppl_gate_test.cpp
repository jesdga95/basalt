// tests/program/ppl_gate_test.cpp - the quality gate over a small base file: its shape checks, and the row of a chunk it reads.
#include "basalt/platform/system.hpp"
#include "basalt/program/ppl_gate.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using basalt::program::PplGate;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)

// Odd vocabulary, so a row carries its padding. Each row's log-probs are a normalized ramp that depends on the chunk and the row.
// Chunk 2 intentionally carries an out-of-range target token in its scored half to verify bounds validation.
constexpr int kCtx = 8, kVocab = 7, kChunks = 3;
constexpr int kRows = kCtx - 1 - kCtx / 2;

static float base_lp(int chunk, int row, int i) {
    double sum = 0.0;
    for (int j = 0; j < kVocab; ++j) sum += std::exp(-0.5 * j);
    return (float) (-0.5 * ((i + chunk + row) % kVocab) - std::log(sum));
}

static void write_base(const std::string& path) {
    std::ofstream f(path, std::ios::binary);
    f.write("_logits_", 8);
    const uint32_t ctx = kCtx;
    const int32_t v = kVocab, c = kChunks;
    f.write((const char*) &ctx, 4);
    f.write((const char*) &v, 4);
    f.write((const char*) &c, 4);
    for (int k = 0; k < kChunks; ++k)
        for (int i = 0; i < kCtx; ++i) {
            const int32_t t = (k == 2 && i == kCtx - 1) ? kVocab : (k * 3 + i) % kVocab;
            f.write((const char*) &t, 4);
        }
    const float scale = 0.001f, lo = -20.0f;
    for (int k = 0; k < kChunks; ++k)
        for (int r = 0; r < kRows; ++r) {
            f.write((const char*) &scale, 4);
            f.write((const char*) &lo, 4);
            for (int i = 0; i < kVocab + 1; ++i) {
                const uint16_t q = i < kVocab ? (uint16_t) std::lround((base_lp(k, r, i) - lo) / scale) : 0;
                f.write((const char*) &q, 2);
            }
        }
}

int main() {
    const auto dir = std::filesystem::temp_directory_path() / ("basalt-ppl-gate-" + std::to_string((long long) basalt::platform::process_id()));
    std::filesystem::create_directories(dir);
    const std::string base = (dir / "base.kld").string(), out = (dir / "rows.tsv").string();
    write_base(base);
    PplGate::configure(base, out);
    PplGate& gate = PplGate::get();
    PplGate::Session g(gate);
    CHECK(gate.available());
    CHECK(g.first() == kCtx / 2);
    CHECK(g.end() == kCtx - 1);

    std::vector<int64_t> prompt;
    for (int i = 0; i <= kCtx / 2; ++i) prompt.push_back((3 + i) % kVocab);   // chunk 1's first half
    std::string err;
    CHECK(!g.begin(1, prompt.data(), (int64_t) prompt.size(), kVocab + 1, err));          // another vocabulary
    CHECK(!g.begin(kChunks, prompt.data(), (int64_t) prompt.size(), kVocab, err));        // no such chunk
    CHECK(!g.begin(1, prompt.data(), (int64_t) prompt.size() - 1, kVocab, err));          // a short prompt
    CHECK(!g.begin(0, prompt.data(), (int64_t) prompt.size(), kVocab, err));              // another chunk's tokens
    {
        std::vector<int64_t> bad_chunk_prompt;
        for (int i = 0; i <= kCtx / 2; ++i) bad_chunk_prompt.push_back((6 + i) % kVocab);
        CHECK(!g.begin(2, bad_chunk_prompt.data(), (int64_t) bad_chunk_prompt.size(), kVocab, err));   // out-of-range target token
    }
    CHECK(g.begin(1, prompt.data(), (int64_t) prompt.size(), kVocab, err));
    CHECK(g.token(kCtx - 1) == (3 + kCtx - 1) % kVocab);

    // The base's own row scores nothing; the row before it, read in its place, scores more.
    std::vector<float> own(kVocab), other(kVocab);
    for (int i = 0; i < kVocab; ++i) {
        own[(size_t) i] = base_lp(1, 2, i);
        other[(size_t) i] = base_lp(1, 1, i);
    }
    CHECK(g.score(g.first() + 2, std::vector<float>(own), err));
    CHECK(g.score(g.first() + 2, std::vector<float>(other), err));
    // Re-calling begin() while an async score() is still pending must drain pending_ safely before touching tok_.
    CHECK(g.begin(1, prompt.data(), (int64_t) prompt.size(), kVocab, err));
    // Out-of-range pos fails cleanly in wait().
    CHECK(g.score(g.first() - 1, std::vector<float>(own), err));
    CHECK(!g.wait(err));
    CHECK(g.finish(err));

    std::ifstream rows(out);
    std::string line;
    std::vector<std::vector<std::string>> got;
    while (std::getline(rows, line)) {
        std::istringstream in(line);
        std::vector<std::string> c;
        for (std::string x; std::getline(in, x, '\t');) c.push_back(x);
        got.push_back(c);
    }
    CHECK(got.size() == 2);
    if (got.size() == 2) {
        CHECK(got[0][0] == "1");
        CHECK(got[0][1] == std::to_string(kCtx / 2 + 2));
        CHECK(std::atof(got[0][4].c_str()) > 0.0);
        const double same = std::atof(got[0][5].c_str()), moved = std::atof(got[1][5].c_str());
        CHECK(std::fabs(same) < 2e-2);
        CHECK(moved > same + 0.01);
        CHECK(got[0][6] == "1");
    }
    // Two sessions interleaved: each keeps its own chunk and tokens, and every row lands under its own chunk tag.
    {
        PplGate::Session s0(gate), s1(gate);
        std::vector<int64_t> prompt0;
        for (int i = 0; i <= kCtx / 2; ++i) prompt0.push_back(i % kVocab);   // chunk 0's first half
        CHECK(s0.begin(0, prompt0.data(), (int64_t) prompt0.size(), kVocab, err));
        CHECK(s1.begin(1, prompt.data(), (int64_t) prompt.size(), kVocab, err));
        std::vector<float> lp0(kVocab), lp1(kVocab);
        for (int i = 0; i < kVocab; ++i) {
            lp0[(size_t) i] = base_lp(0, 1, i);
            lp1[(size_t) i] = base_lp(1, 1, i);
        }
        CHECK(s0.score(s0.first() + 1, std::vector<float>(lp0), err));
        CHECK(s1.score(s1.first() + 1, std::vector<float>(lp1), err));
        CHECK(s0.finish(err));
        CHECK(s1.finish(err));
        std::ifstream rows2(out);
        std::vector<std::vector<std::string>> all;
        while (std::getline(rows2, line)) {
            std::istringstream in(line);
            std::vector<std::string> c;
            for (std::string x; std::getline(in, x, '\t');) c.push_back(x);
            all.push_back(c);
        }
        CHECK(all.size() == 4);
        int seen0 = 0, seen1 = 0;
        for (const auto& r : all) {
            if (r.size() < 3) continue;
            if (r[0] == "0" && r[1] == std::to_string(kCtx / 2 + 1)) { ++seen0; CHECK(r[2] == std::to_string((kCtx / 2 + 2) % kVocab)); }
            if (r[0] == "1" && r[1] == std::to_string(kCtx / 2 + 1)) { ++seen1; CHECK(r[2] == std::to_string((3 + kCtx / 2 + 2) % kVocab)); }
        }
        CHECK(seen0 == 1 && seen1 == 1);
    }
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    if (g_fail == 0) std::printf("ppl_gate_test OK\n");
    return g_fail == 0 ? 0 : 1;
}
