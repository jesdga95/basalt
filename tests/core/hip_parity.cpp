#include "stq_attention_fixture.hpp"
#include "basalt/core/hip.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "../kernels/stq_pair1_fixtures.hpp"
#include "hip_parity_kernels.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using basalt::core::HipArena;
using basalt::core::HipModule;
using Slice = HipArena::Slice;
using Values = std::vector<float>;
namespace k = basalt::kernels;
namespace cpu = k::cpu;

struct Fixture {
    HipModule& module;
    HipArena arena;

    Fixture(HipModule& m, size_t bytes) : module(m), arena(bytes + 8192) {}

    template<class T>
    Slice upload(const std::vector<T>& data) {
        auto slice = arena.allocate(data.size() * sizeof(T));
        arena.upload(slice, data.data(), slice.size());
        return slice;
    }

    Slice output(size_t count) { return upload(Values(count, std::numeric_limits<float>::quiet_NaN())); }
    void* ptr(Slice s) { return arena.storage().pointer(s.offset()); }

    template<class... Args>
    void run(const char* name, unsigned blocks, Args... args) {
        void* params[] = {&args...};
        module.launch(name, blocks, 128, params);
    }

    Values read(Slice s) {
        Values out(s.size() / sizeof(float));
        arena.download(s, out.data(), s.size());
        return out;
    }
};

template<class T>
void compare(const std::string& name, const Values& actual, const std::vector<T>& ref, double atol, double rtol = 1e-5) {
    if (actual.size() != ref.size()) throw std::runtime_error(name + " size mismatch");
    double absolute = 0, relative = 0, err2 = 0, ref2 = 0;
    size_t worst = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double expected = ref[i], diff = std::abs(actual[i] - expected);
        if (!std::isfinite(diff) || diff > atol + rtol * std::abs(expected)) {
            std::printf("%s[%zu] ref=%.9g gpu=%.9g\n", name.c_str(), i, expected, actual[i]);
            throw std::runtime_error(name + " FP64 reference mismatch");
        }
        absolute = std::max(absolute, diff);
        if (expected && diff / std::abs(expected) > relative) {
            relative = diff / std::abs(expected);
            worst = i;
        }
        err2 += diff * diff;
        ref2 += expected * expected;
    }
    const double norm = std::sqrt(ref2 ? err2 / ref2 : err2);
    std::printf("HIP %s max_abs=%.6g max_rel=%.6g (ref=%.8g gpu=%.8g) relative_L2=%.6g\n",
                name.c_str(), absolute, relative, double(ref[worst]), actual[worst], norm);
    if (norm >= 1e-3) throw std::runtime_error(name + " relative L2 exceeded tolerance");
}

void invariant(const Values& batch, const Values& single) {
    const size_t n = single.size();
    if (std::memcmp(batch.data(), single.data(), n * sizeof(float)) ||
        std::memcmp(batch.data() + batch.size() - n, single.data(), n * sizeof(float)))
        throw std::runtime_error("HIP result changed with batch width or row position");
}

Values inputs(std::mt19937& rng, unsigned rows, unsigned width, float scale = 1.f) {
    Values x(rows * width);
    std::uniform_real_distribution<float> random(-scale, scale);
    for (auto& v : x) v = random(rng);
    std::fill_n(x.begin() + width, width, 0.f);
    std::copy_n(x.begin(), width, x.end() - width);
    return x;
}

void rows(HipModule& module, std::mt19937& rng, const std::string& name, unsigned width) {
    constexpr unsigned batch = 5;
    const bool rms = name == "rmsnorm", reduce = name == "reduce", rope = name == "rope";
    const unsigned stride = reduce ? 1 : width;
    auto x = inputs(rng, batch, width, rms || reduce ? 1.f : 6.f);
    auto w = inputs(rng, batch, width);
    if (rope) {
        for (unsigned i = 0; i < w.size(); i += 2) {
            const double theta = i / width == 2 && i % width >= width / 2 ? 0. : 6. * w[i];
            w[i] = float(std::cos(theta));
            w[i + 1] = float(std::sin(theta));
        }
    }
    std::vector<double> ref(batch * stride);
    for (unsigned r = 0; r < batch; ++r) {
        const auto base = r * width;
        double total = 0;
        for (unsigned j = 0; j < width; ++j) {
            const double v = x[base + j];
            total += rms ? v * v : v;
        }
        if (reduce) {
            ref[r] = total;
            continue;
        }
        for (unsigned j = 0; j < width; ++j) {
            const unsigned i = base + j;
            const double v = x[i];
            if (rms) ref[i] = v * w[j] / std::sqrt(total / width + 1e-5f);
            else if (rope) {
                const auto half = width / 2, idx = base + 2 * (j % half);
                const double partner = j < half ? -x[i + half] : x[i - half];
                ref[i] = v * w[idx] + partner * w[idx + 1];
            } else ref[i] = v / (1. + std::exp(-v)) * (name == "swiglu" ? w[i] : 1.f);
        }
    }
    Fixture f(module, (x.size() + w.size() + ref.size() + stride) * sizeof(float));
    auto a = f.upload(x), b = f.upload(w);
    auto run = [&](unsigned n) {
        auto y = f.output(n * stride);
        if (rope) f.run("rope", n, f.ptr(a), f.ptr(b), f.ptr(y), width);
        else if (reduce || rms) f.run("reduce_rows", n, f.ptr(a), f.ptr(b), f.ptr(y), width, unsigned(rms));
        else f.run("activate", n, f.ptr(a), f.ptr(b), f.ptr(y), width, unsigned(name == "swiglu"));
        return f.read(y);
    };
    const auto got = run(batch);
    compare(name + " " + std::to_string(width), got, ref, reduce ? 1e-4 : 2e-6);
    invariant(got, run(1));
}

void matrix(HipModule& module, std::mt19937& rng, unsigned batch, unsigned cols, unsigned inner) {
    auto x = inputs(rng, batch, inner);
    Values w(cols * inner);
    const float scale = 1.f / std::sqrt(float(inner));
    std::uniform_real_distribution<float> random(-scale, scale);
    for (auto& v : w) v = random(rng);
    std::vector<double> ref(batch * cols);
    for (unsigned r = 0; r < batch; ++r)
        for (unsigned c = 0; c < cols; ++c)
            for (unsigned j = 0; j < inner; ++j)
                ref[r * cols + c] += double(x[r * inner + j]) * w[c * inner + j];

    Fixture f(module, (x.size() + w.size() + ref.size() + cols) * sizeof(float));
    auto a = f.upload(x), b = f.upload(w);
    auto run = [&](unsigned n) {
        auto y = f.output(n * cols);
        f.run("matmul", n * cols, f.ptr(a), f.ptr(b), f.ptr(y), cols, inner);
        return f.read(y);
    };
    const auto got = run(batch);
    compare("matmul " + std::to_string(cols) + "x" + std::to_string(inner), got, ref, 5e-6);
    invariant(got, run(1));
}

struct PairLayout {
    unsigned inner, n, window;
    cpu::StqPair code;
};
static_assert(sizeof(PairLayout) == 28);

struct Matrix {
    int type;
    unsigned cols, inner;
    std::vector<uint8_t> packed;
    std::vector<uint16_t> in, out;

    Matrix(int id, unsigned c, unsigned d, std::mt19937& rng)
        : type(id), cols(c), inner(d), packed(cpu::stq_pair_matrix_bytes(id, d, c)), in(d), out(c) {
        for (size_t i = 0; i < packed.size(); i += 4) {
            const uint32_t word = rng();
            std::memcpy(packed.data() + i, &word, sizeof(word));
        }
        std::uniform_real_distribution<float> random(.25f, 1.5f);
        for (auto& h : in) h = k::f16_from_f32((rng() & 1 ? 1.f : -1.f) * random(rng));
        for (auto& h : out) h = k::f16_from_f32((rng() & 1 ? 1.f : -1.f) * random(rng) / std::sqrt(float(d)));
    }

    Values reference(const Values& x) const {
        const auto n = int(x.size() / inner);
        Values y(n * cols);
        cpu::stq_dense_ref_f64(type, packed.data(), in.data(), out.data(), inner, cols, x.data(), inner, n, y.data(), cols);
        return y;
    }

    Slice project(Fixture& f, Slice input, unsigned batch, bool bf16 = false, bool decode = false) const {
        const auto rate = unsigned(cpu::stq_pair_n(type));
        const PairLayout layout{inner, rate, unsigned(cpu::stq_pair_window(type)), cpu::stq_pair_row(rate)};
        const auto w = f.upload(packed);
        if (decode) {
            Values ref(inner * cols);
            cpu::stq_dequant_inner(type, packed.data(), inner, cols, ref.data());
            const auto y = f.output(ref.size());
            f.run("decode_pairs", inner * cols / 256, f.ptr(w), f.ptr(y), layout);
            if (std::memcmp(f.read(y).data(), ref.data(), y.size()))
                throw std::runtime_error("PAIR1 decode mismatch for type " + std::to_string(type));
        }
        const auto a = f.output(batch * inner), b = f.output(batch * cols), y = f.output(batch * cols);
        f.run("hadamard", batch * inner / 128, f.ptr(input), f.ptr(f.upload(in)), f.ptr(a), inner, 0u, unsigned(bf16));
        f.run("project_pairs", batch * cols, f.ptr(a), f.ptr(w), f.ptr(b), cols, layout);
        f.run("hadamard", batch * cols / 128, f.ptr(b), f.ptr(f.upload(out)), f.ptr(y), cols, 1u, 0u);
        return y;
    }
};

void projection(HipModule& module, std::mt19937& rng, int type, unsigned cols, unsigned inner, bool bf16, const char* path = nullptr) {
    Matrix m(type, cols, inner, rng);
    if (path) read_stq_attention(m, path);
    if (!bf16) {
        size_t offset = 0;
        for (const auto& rate : stq_pair1_fixtures::kPairRates) {
            if (rate.n == cpu::stq_pair_n(type)) {
                std::memcpy(m.packed.data(), stq_pair1_fixtures::kPairTiles + offset, 3 * rate.n * sizeof(uint16_t));
                break;
            }
            offset += 3 * rate.n;
        }
    }
    auto x = inputs(rng, 4, inner);
    std::vector<uint16_t> packed;
    if (bf16) {
        for (auto& v : x) {
            packed.push_back(k::bf16_from_f32(v));
            v = k::f32_from_bf16(packed.back());
        }
    }
    auto run = [&](unsigned n) {
        const bool decode = !bf16 && n > 1;
        const size_t extra = decode ? inner * cols * sizeof(float) : 0;
        Fixture f(module, m.packed.size() + extra + (inner + cols) * (2 + 8 * n));
        x.resize(n * inner);
        if (bf16) packed.resize(n * inner);
        const auto input = bf16 ? f.upload(packed) : f.upload(x);
        return f.read(m.project(f, input, n, bf16, decode));
    };
    const auto got = run(4);
    const auto label = "STQ type=" + std::to_string(type) + " " + std::to_string(cols) + "x" + std::to_string(inner);
    compare(label, got, m.reference(x), 1e-4, 1e-4);
    invariant(got, run(1));
}

void mlp(HipModule& module, std::mt19937& rng) {
    constexpr unsigned e = 256, hidden = 512;
    const Matrix gate(cpu::stq_pair_type_from_n(32), hidden, e, rng), up(cpu::kStqPairW18TypeBase, hidden, e, rng),
                 down(cpu::stq_pair_type_from_n(40), e, hidden, rng);
    auto x = inputs(rng, 4, e);
    auto run = [&](unsigned n) {
        Fixture f(module, 1 << 20);
        x.resize(n * e);
        auto input = f.upload(x);
        auto g = gate.project(f, input, n), u = up.project(f, input, n), h = f.output(n * hidden);
        f.run("activate", n, f.ptr(g), f.ptr(u), f.ptr(h), hidden, 1u);
        return f.read(down.project(f, h, n));
    };
    const auto got = run(4);
    auto act = gate.reference(x);
    const auto other = up.reference(x);
    for (size_t i = 0; i < act.size(); ++i)
        act[i] = float(act[i] / (1. + std::exp(-double(act[i]))) * other[i]);
    compare("mixed PAIR1 MLP", got, down.reference(act), 1e-4, 1e-4);
    invariant(got, run(1));
}
}  // namespace

void hip_parity() {
    HipModule module(parity_source);
    std::mt19937 rng(42);
    for (const char* op : {"rmsnorm", "reduce"})
        for (unsigned width : {257u, 6656u}) rows(module, rng, op, width);
    for (const char* op : {"silu", "swiglu"})
        for (unsigned width : {257u, 19968u}) rows(module, rng, op, width);
    for (unsigned width : {258u, 128u}) rows(module, rng, "rope", width);
    matrix(module, rng, 17, 31, 67);
    for (auto [cols, inner, rate] : {std::array{8704u, 6656u, 40u}, {6656u, 4096u, 40u}, {19968u, 6656u, 32u},
                                     {6656u, 19968u, 32u}, {4096u, 6656u, 40u}}) {
        matrix(module, rng, 5, cols, inner);
        projection(module, rng, cpu::stq_pair_type_from_n(rate), cols, inner, true);
    }
    for (int type = cpu::kStqPairTypeBase; type < cpu::kStqPairTypeBase + cpu::kStqPairRateCount; ++type)
        projection(module, rng, type, 256, 256, false);
    mlp(module, rng);
}

void hip_stq_attention(const char* path) {
    HipModule module(parity_source);
    std::mt19937 rng(741);
    projection(module, rng, cpu::stq_pair_type_from_n(36), 6656, 4096, true, path);
}
