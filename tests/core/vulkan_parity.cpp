#include "vulkan_dispatch.hpp"

#include "basalt/artifact/dequant.hpp"
#include "basalt/ggml/ggml.h"
#include "models/qwen4exp/meta.hpp"
#include "models/qwen4exp/gguf_ple.hpp"
#include "models/qwen4exp/gguf_tokenizer.hpp"

#include <bit>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {
using Values = std::vector<float>;

struct Fixture {
    const ComputeDevice& gpu;
    const std::string& directory;
    std::mt19937 rng{42};

    Values inputs(size_t n, float scale = 1) {
        Values v(n);
        std::uniform_real_distribution<float> random(-scale, scale);
        for (auto& x : v) x = random(rng);
        return v;
    }

    template<class T = float>
    Values run(const std::string& name, Shape shape, uint32_t gx, uint32_t gy,
               const Values& x, const std::vector<T>& w, const std::vector<double>& ref, double atol) const {
        const auto shader = directory + "/" + name + ".spv";
        const auto bytes = (x.size() + ref.size()) * sizeof(float) + w.size() * sizeof(T);
        VulkanArena arena(bytes + 2 * gpu.alignment, gpu.physical, gpu.device, gpu.queue);
        auto a = arena.allocate(x.size() * sizeof(float), gpu.alignment);
        auto b = arena.allocate(w.size() * sizeof(T), gpu.alignment);
        auto out = arena.allocate(ref.size() * sizeof(float), gpu.alignment);
        Values y(ref.size(), std::numeric_limits<float>::quiet_NaN());
        arena.upload(a, x.data(), a.size());
        arena.upload(b, w.data(), b.size());
        arena.upload(out, y.data(), out.size());
        const double us = dispatch(gpu, arena, a, b, out, shader.c_str(), gx, gy, &shape);
        arena.download(out, y.data(), out.size());
        double absolute = 0, relative = 0;
        size_t worst = 0;
        for (size_t i = 0; i < y.size(); ++i) {
            const double diff = std::abs(y[i] - ref[i]);
            if (!std::isfinite(diff) || diff > atol + 1e-5 * std::abs(ref[i])) {
                std::printf("%s[%zu] expected %.10g, got %.10g\n", name.c_str(), i, ref[i], y[i]);
                throw std::runtime_error("FP64 reference mismatch");
            }
            absolute = std::max(absolute, diff);
            if (ref[i] != 0 && diff / std::abs(ref[i]) > relative) {
                relative = diff / std::abs(ref[i]);
                worst = i;
            }
        }
        std::printf("%s rows=%u cols=%u inner=%u max_abs=%.4g max_rel=%.4g", name.c_str(),
                    shape.rows, shape.cols, shape.inner, absolute, relative);
        if (relative > 1e-3)
            std::printf(" at %zu (ref=%.8g gpu=%.8g)", worst, ref[worst], y[worst]);
        if (us > 0) {
            std::printf(" %.2f us", us);
            if (shape.inner)
                std::printf(" %.4f TFLOP/s", 2.0 * shape.rows * shape.cols * shape.inner / (us * 1e6));
            else
                std::printf(" %.3f GB/s", (bytes - (w.size() == 1 ? sizeof(float) : 0)) / (us * 1000));
        }
        std::puts("");
        return y;
    }

    static void invariant(const Values& single, const Values& batch) {
        const size_t n = single.size();
        if (std::memcmp(single.data(), batch.data(), n * sizeof(float)) ||
            std::memcmp(single.data(), batch.data() + batch.size() - n, n * sizeof(float)))
            throw std::runtime_error("row changed with batch width or position");
    }

    void rows(const std::string& name, uint32_t width) {
        constexpr uint32_t batch = 5;
        const bool rms = name == "rmsnorm", reduce = name == "reduce", rope = name == "rope";
        const bool pair = rope || name == "swiglu";
        const uint32_t stride = reduce ? 1 : width;
        Values x = inputs(batch * width, rms || reduce ? 1 : 6);
        Values w = inputs(pair ? batch * width : rms ? width : 1);
        std::fill_n(x.begin() + width, width, 0.0f);
        if (rope) {
            for (uint32_t i = 0; i < w.size(); i += 2) {
                const double angle = (i % width >= width / 2 && i / width == 2) ? 0.0 : 6.0 * w[i];
                w[i] = float(std::cos(angle));
                w[i + 1] = float(std::sin(angle));
            }
        }
        std::copy_n(x.begin(), width, x.end() - width);
        if (pair) std::copy_n(w.begin(), width, w.end() - width);
        Shape shape{batch, width, 0};
        std::vector<double> ref(batch * stride);
        for (uint32_t row = 0; row < batch; ++row) {
            const auto base = row * width;
            double total = 0;
            for (uint32_t j = 0; j < width; ++j) {
                const double v = x[base + j];
                total += rms ? v * v : v;
            }
            if (reduce) {
                ref[row] = total;
                continue;
            }
            for (uint32_t j = 0; j < width; ++j) {
                const auto i = base + j;
                const double v = x[i];
                if (rms) ref[i] = v * w[j] / std::sqrt(total / width + shape.epsilon);
                else if (rope) {
                    const auto half = width / 2, k = base + 2 * (j % half);
                    const double other = j < half ? -x[i + half] : x[i - half];
                    ref[i] = v * w[k] + other * w[k + 1];
                } else ref[i] = v / (1 + std::exp(-v)) * (pair ? w[i] : 1.0);
            }
        }
        auto evaluate = [&] {
            const bool grouped = rms || reduce;
            return run(name, shape, grouped ? shape.rows : (width + 255) / 256,
                       grouped ? 1 : shape.rows, x, w, ref, reduce ? 1e-4 : 2e-6);
        };
        const auto result = evaluate();
        shape.rows = 1;
        x.resize(width);
        if (pair) w.resize(width);
        ref.resize(stride);
        invariant(evaluate(), result);
    }

    void q8(uint32_t cols, uint32_t inner, const uint8_t* packed = nullptr, const uint8_t* token = nullptr) {
        constexpr uint32_t rows = 3;
        const size_t stride = inner / 32 * 34;
        std::vector<uint8_t> weights(cols * stride);
        Values x = inputs(rows * inner);
        if (packed) {
            std::memcpy(weights.data(), packed, weights.size());
            for (size_t i = 0; i < inner / 32; ++i)
                basalt::dequantize_q8_0(token + i * 34, x.data() + i * 32);
        } else {
            for (size_t i = 0; i < weights.size(); i += 34) {
                weights[i] = uint8_t(rng());
                weights[i + 1] = uint8_t(0x08 + rng() % 4);
                for (size_t j = 2; j < 34; ++j) weights[i + j] = uint8_t(rng());
            }
        }
        std::copy_n(x.begin(), inner, x.end() - inner);
        std::vector<double> ref(rows * cols);
        uint64_t hash = 14695981039346656037ull;
        for (uint32_t c = 0; c < cols; ++c) {
            for (size_t i = 0; i < inner / 32; ++i) {
                float block[32];
                basalt::dequantize_q8_0(weights.data() + c * stride + i * 34, block);
                for (uint32_t r = 0; r < rows; ++r)
                    for (size_t j = 0; j < 32; ++j)
                        ref[r * cols + c] += double(x[r * inner + i * 32 + j]) * block[j];
            }
            hash = (hash ^ std::bit_cast<uint64_t>(ref[c])) * 1099511628211ull;
        }
        if (packed && hash != 0x331ea3b40662d325ull)
            throw std::runtime_error("Qwen4 projection differs from llama.cpp reference");
        auto batch = run("q8_project", {rows, cols, inner}, cols, rows, x, weights, ref, 5e-6);
        x.resize(inner);
        ref.resize(cols);
        invariant(run("q8_project", {1, cols, inner}, cols, 1, x, weights, ref, 5e-6), batch);
    }

    void matrix(uint32_t rows, uint32_t cols, uint32_t inner) {
        Values x = inputs(rows * inner);
        const Values weights = inputs(cols * inner, 1.0f / std::sqrt(float(inner)));
        std::copy_n(x.begin(), inner, x.end() - inner);
        std::vector<double> ref(rows * cols);
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t c = 0; c < cols; ++c) {
                double sum = 0;
                for (uint32_t k = 0; k < inner; ++k)
                    sum += double(x[r * inner + k]) * weights[c * inner + k];
                ref[r * cols + c] = sum;
            }
        }
        const auto batch = run("gemm", {rows, cols, inner}, (cols + 15) / 16, (rows + 15) / 16,
                               x, weights, ref, 5e-6);
        x.resize(inner);
        ref.resize(cols);
        invariant(run("gemv", {1, cols, inner}, cols, 1, x, weights, ref, 5e-6), batch);
    }
};
}  // namespace

void parity(const ComputeDevice& gpu, const std::string& directory) {
    Fixture f{gpu, directory};
    for (const auto* op : {"rmsnorm", "reduce"}) {
        f.rows(op, 257);
        f.rows(op, 6656);
    }
    for (const auto* op : {"silu", "swiglu"}) {
        f.rows(op, 257);
        f.rows(op, 19968);
    }
    f.rows("rope", 258);
    f.rows("rope", 128);
    hc_parity(gpu, directory);
    gdn_parity(gpu, directory);
    qsa_parity(gpu, directory);
    q8_oracle_parity(gpu, directory);
    f.q8(17, 128);
    f.q8(12288, 2048);
    f.matrix(17, 31, 67);
    f.matrix(5, 4096, 6656);
    f.matrix(5, 8704, 6656);
    f.matrix(5, 6656, 4096);
    f.matrix(5, 19968, 6656);
    f.matrix(5, 6656, 19968);
}

// Frozen against llama.cpp 761b4fd69 using ggml_get_type_traits(...)->to_float.
void qwen4_fixture(const ComputeDevice& gpu, const std::string& directory, const char* path) {
    using namespace basalt;
    const auto model = GgufModel::open(path);
    const auto& meta = model.meta();
    const auto error = models::qwen4exp::validate_meta(meta);
    if (!error.empty()) throw std::runtime_error(error);
    program::Tokenizer tokenizer;
    models::qwen4exp::load_gguf_tokenizer(meta, tokenizer);
    std::vector<int32_t> ids;
    std::string why;
    if (!tokenizer.encode("The capital of France is", false, {}, {}, ids, why) ||
        ids != std::vector<int32_t>{760, 6511, 314, 9338, 369})
        throw std::runtime_error("Qwen4 prompt differs from llama.cpp: " + why);
    if (model.size() != 2) throw std::runtime_error("expected two Qwen4 shards");
    uint64_t hash = 14695981039346656037ull;
    for (size_t i = 0; i < model.size(); ++i) {
        const auto& shard = model.shard(i);
        for (const auto& t : shard.tensors()) {
            if (!model.in_bounds(t, i)) throw std::runtime_error("invalid payload " + t.name);
            if (t.type == 0 || t.type == 30) continue;
            const auto width = t.shape.at(0);
            int elems, bytes;
            if (!block_geometry(t, elems, bytes) || width > 8192 || !width || width % elems)
                throw std::runtime_error("invalid row " + t.name);
            const auto rows = t.elements() / width;
            Values row(width);
            for (auto r : {uint64_t(0), rows / 2, rows - 1}) {
                const auto* data = shard.tensor_data(t) + r * (tensor_payload_bytes(t) / rows);
                if (t.type == 2) {
                    for (size_t b = 0; b < width / 32; ++b)
                        dequantize_q4_0(data + b * 18, row.data() + b * 32);
                } else {
                    if (t.type != 8 && t.type != 12 && t.type != 21 && t.type != 23)
                        throw std::runtime_error("unexpected type " + t.name);
                    ggml_get_type_traits(ggml_type(t.type))->to_float(data, row.data(), int64_t(width));
                }
                for (float value : row)
                    hash = (hash ^ std::bit_cast<uint32_t>(value)) * 1099511628211ull;
            }
        }
    }
    if (hash != 0x16639caf258cab7dull) throw std::runtime_error("Qwen4 decoded row mismatch");
    const models::qwen4exp::GgufPle ple(model);
    std::array<int32_t, 2> history{-1, -1};
    std::array<float, 2048> embedding;
    hash = 14695981039346656037ull;
    auto gather = [&](int32_t id) {
        const auto rows = ple.gather(id, history, embedding);
        history = {history[1], id};
        for (size_t h = 0; h < rows.size(); ++h) {
            hash = (hash ^ rows[h]) * 1099511628211ull;
            for (size_t j = 0; j < 128; ++j)
                hash = (hash ^ std::bit_cast<uint32_t>(embedding[h * 128 + j])) * 1099511628211ull;
        }
    };
    for (auto id : ids) gather(id);
    if (hash != 0x334fb506901229e6ull) throw std::runtime_error("Qwen4 prompt PLE mismatch");
    for (auto id : {248044, 0, 760}) gather(id);
    if (hash != 0x16d34e2ea10d1d48ull) throw std::runtime_error("Qwen4 PLE history reset mismatch");
    std::puts("Qwen4 prompt, quantized rows and PLE gather match llama.cpp");
    auto matrix = [&](const char* name, uint64_t rows) {
        const auto* t = meta.find(name);
        if (!t || t->type != 8 || t->shape != std::vector<uint64_t>{2048, rows})
            throw std::runtime_error(std::string("invalid Q8_0 matrix ") + name);
        return meta.tensor_data(*t);
    };
    hc_parity(gpu, directory, &model);
    gdn_parity(gpu, directory, &model);
    Fixture{gpu, directory}.q8(12288, 2048, matrix("blk.0.attn_qkv_gate.weight", 12288),
                               matrix("token_embd.weight", 248320) + ids.front() * 2176);
}
