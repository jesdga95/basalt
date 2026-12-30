#include "vulkan_dispatch.hpp"
#include "matched_q8_fixture.hpp"
#include "matched_q8_tiles.hpp"
#include "models/qwen4exp/vulkan_ple.hpp"

#include "capture.hpp"

using namespace basalt::models::qwen4exp;

void qwen4_ple(const ComputeDevice& gpu, const std::string& directory, const char* path, const char* capture) {
    const auto model = basalt::GgufModel::open(path);
    VulkanArena arena(96 << 20, gpu.physical, gpu.device, gpu.queue);
    VulkanWeights weights(gpu, arena, model, directory);
    VulkanWorkspace work(gpu, arena, directory, 8);
    VulkanPle ple(weights, model);
    const auto hidden = read(capture, "l_last-0.bin", 8192);
    const auto embeddings = read(capture, "ple_embd.bin", 2048);
    const auto keys = read(capture, "blk.1.ple_key.weight.bin", 8192);
    const auto values = read(capture, "blk.1.ple_value.weight.bin", 2048);
    const auto gated = read(capture, "ple_gated_value-1.bin", 8192);
    const auto conv = read(capture, "ple_conv_out-1.bin", 8192);
    auto post = [&](const Values& key, const Values& value, double limit) {
        ple.reset();
        Values g(hidden.size()), c(hidden.size());
        for (size_t t = 0; t < ids.size(); ++t) {
            VulkanPle::Wide k, q;
            VulkanPle::Narrow v;
            std::copy_n(key.data() + t * k.size(), k.size(), k.data());
            std::copy_n(hidden.data() + t * q.size(), q.size(), q.data());
            std::copy_n(value.data() + t * v.size(), v.size(), v.data());
            ple.update(k, q, v, t);
            std::copy(k.begin(), k.end(), g.begin() + t * k.size());
            std::copy(q.begin(), q.end(), c.begin() + t * q.size());
        }
        compare("gated", g, gated, limit);
        compare("conv", c, conv, limit);
        for (size_t i = 0; i < g.size(); ++i) g[i] = hidden[i] + (g[i] + c[i]);
        return g;
    };
    std::puts("Captured CPU projections");
    const auto reference = post(keys, values, 1e-5);
    const auto residual = arena.allocate(8 * 8192 * sizeof(float), gpu.alignment);
    auto run = [&](size_t chunk) {
        ple.reset();
        Values result(hidden.size()), k(keys.size()), v(values.size()), emb(embeddings.size());
        for (size_t t = 0; t < ids.size(); t += chunk) {
            const auto tokens = std::span(ids).subspan(t, std::min(chunk, ids.size() - t));
            const auto bytes = tokens.size() * sizeof(float);
            arena.upload(residual, hidden.data() + 8192 * t, bytes * 8192);
            ple.forward(arena, weights, work, residual, tokens, uint32_t(t));
            arena.download(residual, result.data() + 8192 * t, bytes * 8192);
            arena.download(work.mixed, emb.data() + 2048 * t, bytes * 2048);
            arena.download(work.qkvz, k.data() + 8192 * t, bytes * 8192);
            arena.download(work.result, v.data() + 2048 * t, bytes * 2048);
        }
        if (emb != embeddings) throw std::runtime_error("incorrect PLE gather");
        std::printf("Vulkan projections chunk=%zu\n", chunk);
        compare("key", k, keys, 0.01);
        compare("value", v, values, 0.01);
        const auto replay = post(k, v, 0.01);
        if (replay != result) throw std::runtime_error("incorrect PLE residual");
        compare("residual", result, reference, 0.01);
        return result;
    };
    const auto batch = run(8);
    const auto single = run(1);
    if (std::memcmp(batch.data(), single.data(), batch.size() * sizeof(float)))
        throw std::runtime_error("PLE history changed with chunk size");

    // Test the CPU reference arithmetic separately from native FP32 dense inputs.
    auto check_q8 = [&](const char* name, uint32_t cols, const Values& expected) {
        const auto matrix = weights.q8(name, 2048, cols);
        const auto shader = directory + "/q8_oracle.spv";
        Values actual(expected.size());
        double us = 0;
        for (size_t t = 0; t < ids.size(); t += 8) {
            const auto count = uint32_t(std::min(size_t(8), ids.size() - t));
            const ::Shape shape{count, cols, 2048};
            arena.upload(work.mixed, embeddings.data() + t * 2048, count * 2048 * sizeof(float));
            us += dispatch(gpu, arena, work.mixed, matrix.data, work.qkvz, shader.c_str(), cols, count, &shape);
            arena.download(work.qkvz, actual.data() + t * cols, count * cols * sizeof(float));
        }
        compare(name, actual, expected, 1e-6);
        if (std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)))
            throw std::runtime_error("captured Q8_0 dots differ");
        std::printf("Q8_0 reference %u channels %.2f us\n", cols, us);
    };
    check_q8("blk.1.ple_key.weight", 8192, keys);
    check_q8("blk.1.ple_value.weight", 2048, values);

    const auto oracle = read(capture, "ffn_moe_logits-1.bin", 256);
    VulkanGdnBlock layer(gpu, arena, model, directory, 1, 8);
    const GgufMoe moe(model, 1);
    auto route = [&](const char* label, const Values& input) {
        layer.reset();
        Values logits(oracle.size());
        for (size_t t = 0; t < ids.size(); t += 8) {
            const auto count = std::min(size_t(8), ids.size() - t);
            arena.upload(residual, input.data() + t * 8192, count * 8192 * sizeof(float));
            layer.forward(work, residual, uint32_t(count));
            for (size_t i = 0; i < count; ++i) {
                VulkanPle::Narrow mixed;
                arena.download(work.mixed, mixed.data(), sizeof(mixed), i * sizeof(mixed));
                const auto row = moe.logits(mixed);
                std::copy(row.begin(), row.end(), logits.begin() + (t + i) * 256);
            }
        }
        compare(label, logits, oracle, 0.01);
        const auto selected = GgufMoe::route(std::span<const float, 256>(logits.data() + 2 * 256, 256));
        std::printf("token 314 experts");
        for (int id : selected.ids) std::printf(" %d", id);
        std::printf("\n");
    };
    route("router with captured PLE", reference);
    route("router with native PLE", batch);
}

static void check_q8_shader(const ComputeDevice& gpu, const std::string& path, bool tiled = false) {
    basalt::core::VulkanKernel kernel(gpu, path.c_str(), sizeof(::Shape));
    auto project = [&](auto weights, uint32_t inner, uint32_t cols, auto x, auto result) {
        VulkanArena arena(weights.size_bytes() + (1 << 20), gpu.physical, gpu.device, gpu.queue);
        auto a = arena.allocate(x.size_bytes(), gpu.alignment);
        auto w = arena.allocate(weights.size_bytes(), gpu.alignment);
        auto y = arena.allocate(result.size_bytes(), gpu.alignment);
        arena.upload(a, x.data(), a.size());
        if (tiled) matched::upload_q8_tiles(arena, w, 0, weights, inner, cols);
        else arena.upload(w, weights.data(), w.size());
        const ::Shape shape{uint32_t(x.size() / inner), cols, inner};
        const double us = kernel.run(arena, a, w, y, (cols + 7) / 8, shape.rows, &shape);
        arena.download(y, result.data(), y.size());
        return us;
    };
    if (!tiled) check_matched_projections(project);
    check_tiled_projections(project);
}

void q8_oracle_parity(const ComputeDevice& gpu, const std::string& directory) {
    check_q8_shader(gpu, directory + "/q8_oracle.spv");
    if (gpu.integer_dot) {
        check_q8_shader(gpu, directory + "/q8_dot.spv");
        check_q8_shader(gpu, directory + "/q8_tiles.spv", true);
    }
}
