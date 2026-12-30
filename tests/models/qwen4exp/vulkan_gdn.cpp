#include "basalt/models/qwen4exp/vulkan_block.hpp"
#include "hc_reference.hpp"
#include "moe_reference.hpp"
#include "basalt/models/qwen4exp/gguf_moe.hpp"
#include "vulkan_dispatch.hpp"
#include "basalt/artifact/dequant.hpp"
#include "basalt/models/qwen4exp/vulkan_gdn.hpp"
#include "basalt/models/qwen4exp/vulkan_hc.hpp"
#include "basalt/models/qwen4exp/vulkan_weights.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

namespace {
using namespace basalt::models::qwen4exp;
using Values = std::vector<float>;
using Real = std::vector<double>;
constexpr uint32_t count = 5;

struct Params {
    std::array<float, 32> a, dt;
    std::array<float, 128> gamma;
    std::array<float, 32768> filter;
};

struct Reference {
    Real state = Real(VulkanGdn::state_size), result = Real(count * 4096);

    template<class T> Reference(const Params& p, const std::vector<T>& x, const std::vector<T>& ba) {
        Real prep(8192);
        for (int t = 0; t < int(count); ++t) {
            for (int c = 0; c < 8192; ++c) {
                double v = 0;
                for (int b = 0; b < 4; ++b)
                    if (t + b >= 3) v += double(x[(t + b - 3) * 12288 + c]) * p.filter[4 * c + b];
                prep[c] = v / (1 + std::exp(-v));
            }
            for (int base = 0; base < 4096; base += 128) {
                double ss = 1e-6;
                for (int i = base; i < base + 128; ++i) ss += prep[i] * prep[i];
                for (int i = base; i < base + 128; ++i) prep[i] /= std::sqrt(ss);
            }
            for (int h = 0; h < 32; ++h) {
                const auto* q = prep.data() + (h % 16) * 128;
                const auto* k = q + 2048;
                const double alpha = double(ba[64 * t + 32 + h]) + p.dt[h];
                const double decay = std::exp(p.a[h] * (std::max(alpha, 0.) + std::log1p(std::exp(-std::abs(alpha)))));
                const double beta = 1 / (1 + std::exp(-double(ba[64 * t + h])));
                double ss = 0;
                auto* out = result.data() + t * 4096 + h * 128;
                for (int j = 0; j < 128; ++j) {
                    const int col = h * 128 + j;
                    double sk = 0;
                    for (int i = 0; i < 128; ++i) {
                        auto& s = state[i * 4096 + col];
                        s *= decay;
                        sk += s * k[i];
                    }
                    const double delta = beta * (prep[4096 + col] - sk);
                    for (int i = 0; i < 128; ++i) {
                        auto& s = state[i * 4096 + col];
                        s += delta * k[i];
                        out[j] += s * q[i];
                    }
                    out[j] /= std::sqrt(128.);
                    ss += out[j] * out[j];
                }
                for (int j = 0; j < 128; ++j)
                    out[j] *= p.gamma[j] / std::sqrt(ss / 128 + 1e-6) /
                              (1 + std::exp(-double(x[t * 12288 + 8192 + h * 128 + j])));
            }
        }
    }
};

void check(const char* name, const Values& y, const Real& ref) {
    double absolute = 0, relative = 0, worst = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double d = std::abs(y[i] - ref[i]);
        if (!std::isfinite(d) || d > 1e-5 + 1e-5 * std::abs(ref[i])) {
            std::printf("%s[%zu] expected %.9g got %.9g\n", name, i, ref[i], y[i]);
            throw std::runtime_error("GDN FP64 mismatch");
        }
        absolute = std::max(absolute, d);
        if (ref[i] && d / std::abs(ref[i]) > relative) {
            relative = d / std::abs(ref[i]);
            worst = ref[i];
        }
    }
    std::printf("%s max_abs=%.6g max_rel=%.6g at %.6g\n", name, absolute, relative, worst);
}

void verify(VulkanArena& arena, VulkanGdn& gdn,
            const Params& p, VulkanArena::Slice x, VulkanArena::Slice ba, VulkanArena::Slice filter) {
    Values input(count * 12288), gates(count * 64), output(count * 4096), state(VulkanGdn::state_size);
    arena.download(x, input.data(), x.size());
    arena.download(ba, gates.data(), ba.size());
    const Reference ref(p, input, gates);
    const auto us = gdn.step(x, ba, filter, count);
    arena.download(gdn.output(), output.data(), gdn.output().size());
    arena.download(gdn.state(), state.data(), gdn.state().size());
    std::printf("GDN %u tokens %.2f us\n", count, us);
    check("gdn_output", output, ref.result);
    check("gdn_state", state, ref.state);
    gdn.reset();
    Values chunk(output.size()), final_state(state.size());
    size_t start = 0;
    for (uint32_t n : {1, 3, 1}) {
        auto sub = [&](VulkanArena::Slice s) {
            return arena.slice(s, start * (s.size() / count), n * (s.size() / count));
        };
        gdn.step(sub(x), sub(ba), filter, n);
        arena.download(gdn.output(), chunk.data() + start * 4096, gdn.output().size());
        start += n;
    }
    arena.download(gdn.state(), final_state.data(), gdn.state().size());
    if (std::memcmp(chunk.data(), output.data(), output.size() * sizeof(float)) ||
        std::memcmp(state.data(), final_state.data(), state.size() * sizeof(float)))
        throw std::runtime_error("GDN changed with chunking or reset");
    gdn.reset();
    gdn.step(x, ba, filter, count);
}
}  // namespace

void gdn_parity(const ComputeDevice& gpu, const std::string& dir, const basalt::GgufModel* model) {
    VulkanArena arena(64 << 20, gpu.physical, gpu.device, gpu.queue);
    std::array<float, 256> ties{};
    const auto uniform = GgufMoe::route(ties);
    for (int i = 0; i < 8; ++i)
        if (uniform.ids[i] != i || uniform.weights[i] != 0.125f) throw std::runtime_error("router tie order");
    Params p;
    auto buffer = [&](size_t n) { return arena.allocate(n * sizeof(float), gpu.alignment); };
    auto x = buffer(count * 12288), ba = buffer(count * 64), filter = buffer(p.filter.size());
    if (!model) {
        std::mt19937 rng{774};
        std::uniform_real_distribution<float> random(-1, 1);
        for (auto& a : p.a) a = -std::abs(random(rng));
        for (auto& v : p.dt) v = random(rng);
        for (auto& v : p.gamma) v = random(rng);
        for (auto& v : p.filter) v = random(rng);
        for (auto s : {x, ba}) {
            Values data(s.size() / sizeof(float));
            for (auto& v : data) v = random(rng);
            arena.upload(s, data.data(), s.size());
        }
        arena.upload(filter, p.filter.data(), filter.size());
        VulkanGdn gdn(gpu, arena, dir, count, p.a, p.dt, p.gamma);
        verify(arena, gdn, p, x, ba, filter);
        return;
    }
    VulkanWeights w(gpu, arena, *model, dir);
    auto load = [&](const char* name, auto& dest, std::vector<uint64_t> shape) {
        std::memcpy(dest.data(), w.tensor(name, 0, shape), dest.size() * sizeof(float));
    };
    load("blk.0.ssm_a", p.a, {32});
    load("blk.0.ssm_dt.bias", p.dt, {32});
    load("blk.0.ssm_norm.weight", p.gamma, {128});
    load("blk.0.ssm_conv1d.weight", p.filter, {4, 8192});
    arena.upload(filter, p.filter.data(), filter.size());
    const auto* table = w.tensor("token_embd.weight", 8, {2048, 248320});
    const unsigned ids[count] = {760, 6511, 314, 9338, 369};
    Values initial(count * 8192);
    for (size_t t = 0; t < count; ++t)
        for (size_t i = 0; i < 8192; i += 32)
            basalt::dequantize_q8_0(table + (ids[t] * 64 + i / 32 % 64) * 34, initial.data() + t * 8192 + i);
    const auto residual = w.upload(initial.data(), initial.size() * sizeof(float));
    const auto mixed = buffer(count * 2048), block = buffer(count * 2048);
    VulkanHc hc(gpu, arena, dir, count);
    hc.mix({w.upload(w.tensor("blk.0.hc_attn_norm.weight", 0, {8192}), 8192 * sizeof(float)),
            w.q8("blk.0.hc_attn_down_inject.weight", 8192, 260).data,
            w.q8("blk.0.hc_attn_up.weight", 256, 8192).data}, residual, mixed, count);
    w.project(w.q8("blk.0.attn_qkv_gate.weight", 2048, 12288), mixed, x, count);
    w.project(w.q8("blk.0.ssm_beta_alpha.weight", 2048, 64), mixed, ba, count);
    VulkanGdn gdn(gpu, arena, dir, count, p.a, p.dt, p.gamma);
    verify(arena, gdn, p, x, ba, filter);
    w.project(w.q8("blk.0.ssm_out.weight", 4096, 2048), gdn.output(), block, count);
    hc.combine(block);
    Values result(initial.size());
    arena.download(residual, result.data(), residual.size());
    // Independent FP64 path from embeddings through both projections and the residual.
    Real cpu_mix, inject;
    Values gamma(8192);
    load("blk.0.hc_attn_norm.weight", gamma, {8192});
    qwen4_reference::mix(initial, gamma.data(), w.tensor("blk.0.hc_attn_down_inject.weight", 8, {8192, 260}),
                         w.tensor("blk.0.hc_attn_up.weight", 8, {256, 8192}), cpu_mix, inject);
    auto project = [&](const char* name, const Real& in, size_t cols) {
        const size_t inner = in.size() / count;
        const auto* weights = w.tensor(name, 8, {inner, cols});
        Real out;
        for (size_t t = 0; t < count; ++t) {
            Real row(in.begin() + t * inner, in.begin() + (t + 1) * inner);
            auto y = qwen4_reference::project(weights, row, cols);
            out.insert(out.end(), y.begin(), y.end());
        }
        return out;
    };
    const Reference cpu(p, project("blk.0.attn_qkv_gate.weight", cpu_mix, 12288),
                        project("blk.0.ssm_beta_alpha.weight", cpu_mix, 64));
    const auto cpu_block = project("blk.0.ssm_out.weight", cpu.result, 2048);
    check("gdn_residual", result, qwen4_reference::combine(initial, inject, cpu_block));

    hc.mix({w.upload(w.tensor("blk.0.hc_ffn_norm.weight", 0, {8192}), 8192 * sizeof(float)),
            w.q8("blk.0.hc_ffn_down_inject.weight", 8192, 260).data,
            w.q8("blk.0.hc_ffn_up.weight", 256, 8192).data}, residual, mixed, count);
    Values ffn_input(count * 2048), ffn_output(count * 2048);
    arena.download(mixed, ffn_input.data(), mixed.size());
    Real expected;
    for (unsigned layer : {0u, 3u}) {
        const GgufMoe moe(*model, layer);
        Values actual;
        Real ref;
        double max_weight = 0;
        for (unsigned t = 0; t < (layer ? 1u : count); ++t) {
            std::span<const float, 2048> in(ffn_input.data() + 2048 * t, 2048);
            std::array<float, 2048> y;
            const auto route = moe.forward(in, y);
            const qwen4_reference::Moe oracle(*model, layer, in);
            std::printf("layer %u input %u experts", layer, t);
            for (size_t i = 0; i < route.ids.size(); ++i) {
                if (route.ids[i] != oracle.ids[i]) throw std::runtime_error("expert selection mismatch");
                max_weight = std::max(max_weight, std::abs(route.weights[i] - oracle.weights[i]));
                std::printf(" %d", route.ids[i]);
            }
            std::puts("");
            actual.insert(actual.end(), y.begin(), y.end());
            ref.insert(ref.end(), oracle.output.begin(), oracle.output.end());
        }
        std::printf("router weight max_abs=%.6g\n", max_weight);
        if (max_weight > 1e-5) throw std::runtime_error("expert probability mismatch");
        check("moe", actual, ref);
        if (!layer) {
            ffn_output = actual;
            expected = ref;
        }
    }
    arena.upload(block, ffn_output.data(), block.size());
    hc.combine(block);
    load("blk.0.hc_ffn_norm.weight", gamma, {8192});
    qwen4_reference::mix(result, gamma.data(), w.tensor("blk.0.hc_ffn_down_inject.weight", 8, {8192, 260}),
                         w.tensor("blk.0.hc_ffn_up.weight", 8, {256, 8192}), cpu_mix, inject);
    check("ffn_mix", ffn_input, cpu_mix);
    const auto expected_residual = qwen4_reference::combine(result, inject, expected);
    arena.download(residual, result.data(), residual.size());
    check("ffn_residual", result, expected_residual);

    VulkanArena session(64 << 20, gpu.physical, gpu.device, gpu.queue);
    VulkanWorkspace work(gpu, session, dir, count);
    VulkanGdnBlock first(gpu, session, *model, dir, 0, count);
    const auto wide = session.allocate(residual.size(), gpu.alignment);
    session.upload(wide, initial.data(), wide.size());
    Values replay(initial.size());
    size_t start = 0;
    for (uint32_t n : {2, 1, 2}) {
        first.forward(work, session.slice(wide, start * 32768, n * 32768), n);
        start += n;
    }
    session.download(wide, replay.data(), wide.size());
    if (std::memcmp(result.data(), replay.data(), wide.size()))
        throw std::runtime_error("chunked block zero differs from checked sublayers");
    first.reset();
    session.upload(wide, initial.data(), wide.size());
    first.forward(work, wide, count);
    session.download(wide, replay.data(), wide.size());
    if (std::memcmp(result.data(), replay.data(), wide.size()))
        throw std::runtime_error("block zero reset differs from checked sublayers");
    std::printf("block 0 replay exact, arena used %llu bytes\n", (unsigned long long) session.used());
}
