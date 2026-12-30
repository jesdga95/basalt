#include "stq_attention_fixture.hpp"
#include "vulkan_dispatch.hpp"
#include "../kernels/stq_pair1_fixtures.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/f16_bits.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

namespace {
namespace cpu = basalt::kernels::cpu;
namespace k = basalt::kernels;
using Slice = VulkanArena::Slice;
using Values = std::vector<float>;

struct Matrix {
    int type;
    uint32_t cols, inner;
    std::vector<uint8_t> packed;
    std::vector<uint16_t> in, out;

    Matrix(int id, uint32_t c, uint32_t d)
        : type(id), cols(c), inner(d), packed(cpu::stq_pair_matrix_bytes(id, d, c)), in(d), out(c) {}

    Matrix(int id, uint32_t c, uint32_t d, std::mt19937& rng) : Matrix(id, c, d) {
        for (size_t i = 0; i < packed.size(); i += 4) {
            const uint32_t word = rng();
            std::memcpy(packed.data() + i, &word, sizeof(word));
        }
        std::uniform_real_distribution<float> scale(0.25f, 1.5f);
        for (auto& h : in) h = k::f16_from_f32((rng() & 1 ? 1.f : -1.f) * scale(rng));
        for (auto& h : out) h = k::f16_from_f32((rng() & 1 ? 1.f : -1.f) * scale(rng) / std::sqrt(float(d)));
    }

    Values reference(const Values& x) const {
        const auto rows = x.size() / inner;
        Values y(rows * cols);
        cpu::stq_dense_ref_f64(type, packed.data(), in.data(), out.data(), inner, cols, x.data(), inner,
                               int(rows), y.data(), cols);
        return y;
    }

    size_t bytes(uint32_t rows) const {
        return packed.size() + 2 * (inner + cols) + 4 * rows * (inner + 2 * cols);
    }
};

struct Projection {
    uint32_t rows, cols, inner, n, window;
    cpu::StqPair code;
};
static_assert(sizeof(Projection) == 36);

struct Transform {
    uint32_t width, output_stage, bf16;
};

struct Fixture {
    const ComputeDevice& gpu;
    const std::string& dir;
    VulkanArena arena;

    Fixture(const ComputeDevice& g, const std::string& path, size_t bytes)
        : gpu(g), dir(path), arena(bytes + 32 * g.alignment, g.physical, g.device, g.queue) {}

    Slice allocate(size_t bytes) { return arena.allocate(bytes, gpu.alignment); }

    template <class T> Slice upload(const std::vector<T>& v) {
        const auto s = allocate(v.size() * sizeof(T));
        arena.upload(s, v.data(), s.size());
        return s;
    }

    Values read(Slice s) {
        Values y(s.size() / sizeof(float));
        arena.download(s, y.data(), s.size());
        return y;
    }

    double launch(const char* op, Slice x, Slice w, Slice y, uint32_t gx, uint32_t gy, PushConstants args) {
        return dispatch(gpu, arena, x, w, y, (dir + "/" + op + ".spv").c_str(), gx, gy, args);
    }

    Slice project(const Matrix& m, Slice input, bool bf16, bool check_tiles) {
        const uint32_t rows = uint32_t(input.size() / (bf16 ? 2 : 4) / m.inner);
        const uint32_t n = cpu::stq_pair_n(m.type), window = cpu::stq_pair_window(m.type);
        const Projection params{rows, m.cols, m.inner, n, window, cpu::stq_pair_row(n)};
        const auto w = upload(m.packed);
        if (check_tiles) {
            Values expected(m.inner * m.cols);
            cpu::stq_dequant_inner(m.type, m.packed.data(), m.inner, m.cols, expected.data());
            const auto decoded = allocate(expected.size() * sizeof(float));
            launch("stq_decode", input, w, decoded, m.inner / 16, m.cols / 16, &params);
            const auto actual = read(decoded);
            for (size_t i = 0, seen = 0; i < actual.size() && seen < 6; ++i) {
                if (std::memcmp(&actual[i], &expected[i], 4)) {
                    std::printf("weight %zu got %a expected %a\n", i, actual[i], expected[i]);
                    ++seen;
                }
            }
            if (std::memcmp(actual.data(), expected.data(), decoded.size()))
                throw std::runtime_error("PAIR1 weight bits differ for type " + std::to_string(m.type));
        }
        const Transform before{m.inner, 0, bf16}, after{m.cols, 1, 0};
        const auto x = allocate(rows * m.inner * 4);
        const auto u = allocate(rows * m.cols * 4);
        const auto y = allocate(u.size());
        const double prep = launch("stq_transform", input, upload(m.in), x, m.inner / 128, rows, &before);
        const double dot = launch("stq_project", x, w, u, m.cols / 8, rows, &params);
        const double finish = launch("stq_transform", u, upload(m.out), y, m.cols / 128, rows, &after);
        if (rows > 1 && m.inner > 512 && dot > 0) {
            std::printf("W%u n=%u T=%u %ux%u transform/project/finish %.2f/%.2f/%.2f us, %.3f GB/s packed\n",
                        window, n, rows, m.cols, m.inner, prep, dot, finish, w.size() / (dot * 1000));
        }
        return y;
    }
};

struct Errors {
    double absolute = 0, relative = 0, norm = 0;
    double worst_ref = 0, worst_gpu = 0;

    void report() const {
        std::printf("max_abs=%.6g max_rel=%.6g (ref=%.8g gpu=%.8g) worst_relative_L2=%.6g\n",
                    absolute, relative, worst_ref, worst_gpu, norm);
    }

    void compare(const Values& got, const Values& expected) {
        if (got.size() != expected.size()) throw std::runtime_error("projection shape mismatch");
        double err2 = 0, ref2 = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            const double ref = expected[i], diff = std::abs(double(got[i]) - ref);
            if (!std::isfinite(diff) || diff > 1e-4 + 1e-4 * std::abs(ref))
                throw std::runtime_error("STQ reference mismatch at index " + std::to_string(i));
            absolute = std::max(absolute, diff);
            if (ref != 0 && diff / std::abs(ref) > relative) {
                relative = diff / std::abs(ref);
                worst_ref = ref;
                worst_gpu = got[i];
            }
            err2 += diff * diff;
            ref2 += ref * ref;
        }
        norm = std::max(norm, ref2 ? std::sqrt(err2 / ref2) : std::sqrt(err2));
        if (norm >= 1e-3) throw std::runtime_error("STQ relative L2 error exceeded tolerance");
    }
};

Values inputs(uint32_t width, std::mt19937& rng) {
    Values x(4 * width);
    std::normal_distribution<float> normal;
    for (auto& v : x) v = normal(rng);
    std::fill_n(x.begin() + width, width, 0.f);
    std::copy_n(x.begin(), width, x.end() - width);
    return x;
}

void check_matrix(const ComputeDevice& gpu, const std::string& dir, const Matrix& m, bool bf16, bool tiles,
                  std::mt19937& rng, Errors& errors) {
    Values x = inputs(m.inner, rng);
    std::vector<uint16_t> packed;
    if (bf16) {
        for (auto& v : x) {
            packed.push_back(k::bf16_from_f32(v));
            v = k::f32_from_bf16(packed.back());
        }
    }
    auto run = [&](uint32_t rows) {
        const size_t decode = tiles && rows > 1 ? size_t(m.inner) * m.cols * 4 : 0;
        Fixture f(gpu, dir, m.bytes(rows) + rows * m.inner * 4 + decode);
        const auto input = bf16 ? f.upload(packed) : f.upload(x);
        return f.read(f.project(m, input, bf16, decode != 0));
    };
    const auto got = run(4);
    errors.compare(got, m.reference(x));
    x.resize(m.inner);
    if (bf16) packed.resize(m.inner);
    const auto single = run(1);
    for (const auto i : {0u, 3u})
        if (std::memcmp(single.data(), got.data() + i * m.cols, m.cols * sizeof(float)))
            throw std::runtime_error("STQ batch or position changed output bits");
}

void mixed_mlp(const ComputeDevice& gpu, const std::string& dir, std::mt19937& rng, Errors& errors) {
    constexpr uint32_t e = 256, f = 512, rows = 4;
    const Matrix gate(cpu::stq_pair_type_from_n(32), f, e, rng), up(cpu::kStqPairW18TypeBase, f, e, rng),
                 down(cpu::stq_pair_type_from_n(40), e, f, rng);
    Fixture test(gpu, dir, gate.bytes(rows) + up.bytes(rows) + down.bytes(rows) + rows * (e + f) * 4);
    const auto x = inputs(e, rng);
    const auto input = test.upload(x);
    const auto g = test.project(gate, input, false, false);
    const auto u = test.project(up, input, false, false);
    const auto h = test.allocate(rows * f * 4);
    const Shape shape{rows, f, 0};
    test.launch("swiglu", g, u, h, f / 256, rows, &shape);
    const auto result = test.read(test.project(down, h, false, false));
    auto act = gate.reference(x);
    const auto other = up.reference(x);
    for (size_t i = 0; i < act.size(); ++i)
        act[i] = float(act[i] / (1.0 + std::exp(-double(act[i]))) * other[i]);
    errors.compare(result, down.reference(act));
}
}  // namespace

void stq_parity(const ComputeDevice& gpu, const std::string& directory) {
    std::mt19937 rng(317);
    Errors errors;
    for (int type = cpu::kStqPairTypeBase; type < cpu::kStqPairTypeBase + cpu::kStqPairRateCount; ++type) {
        Matrix m(type, 256, 256, rng);
        const int n = cpu::stq_pair_n(type);
        size_t offset = 0;
        for (const auto& rate : stq_pair1_fixtures::kPairRates) {
            if (rate.n == n) {
                std::memcpy(m.packed.data(), stq_pair1_fixtures::kPairTiles + offset, 3 * n * sizeof(uint16_t));
                break;
            }
            offset += 3 * rate.n;
        }
        check_matrix(gpu, directory, m, false, true, rng, errors);
    }
    std::puts("All PAIR1 types bit-exact against CPU dequantization");
    for (auto [cols, inner, n] : {std::array{8704, 6656, 40}, {6656, 4096, 40}, {19968, 6656, 32},
                                  {6656, 19968, 32}, {4096, 6656, 40}}) {
        Matrix m(cpu::stq_pair_type_from_n(n), cols, inner, rng);
        check_matrix(gpu, directory, m, true, false, rng, errors);
    }
    mixed_mlp(gpu, directory, rng, errors);
    errors.report();
}

// Optional raw PAIR1 projection from the pinned fixture in milestone.md.
void stq_attention_fixture(const ComputeDevice& gpu, const std::string& directory, const char* path) {
    Matrix m(cpu::stq_pair_type_from_n(36), 6656, 4096);
    read_stq_attention(m, path);
    std::mt19937 rng(741);
    Errors errors;
    check_matrix(gpu, directory, m, true, false, rng, errors);
    errors.report();
}
