#include "vulkan_dispatch.hpp"
#include "basalt/models/qwen4exp/vulkan_session.hpp"
#include "capture.hpp"

// Sixth cached decision. Cross the two final mixer outputs with both projection arithmetics.
void qwen4_head(const ComputeDevice& gpu, const std::string& directory, const char* path, const char* capture) {
    using namespace basalt::models::qwen4exp;
    constexpr auto vocab = VulkanSession::vocab;
    const auto model = basalt::GgufModel::open(path);
    VulkanArena arena(576 << 20, gpu.physical, gpu.device, gpu.queue);
    VulkanWeights w(gpu, arena, model, directory);
    VulkanHc hc(gpu, arena, directory, 1);
    VulkanHc::Weights head{w.upload(w.tensor("output_hc_norm.weight", 0, {8192}), 32768),
                           w.q8("output_hc_down.weight", 8192, 256).data,
                           w.q8("output_hc_up.weight", 256, 8192).data};
    const auto matrix = w.q8("output.weight", 2048, vocab);
    auto x = arena.allocate(2048 * sizeof(float), gpu.alignment);
    auto y = arena.allocate(vocab * sizeof(float), gpu.alignment);
    auto residual = arena.allocate(8192 * sizeof(float), gpu.alignment);
    auto project = [&](const char* label, const Values& input, bool oracle, int expected_id) {
        arena.upload(x, input.data(), x.size());
        if (oracle) {
            const ::Shape shape{1, vocab, 2048};
            const auto gx = std::min(vocab, gpu.limits.maxComputeWorkGroupCount[0]);
            dispatch(gpu, arena, x, matrix.data, y, (directory + "/q8_oracle.spv").c_str(),
                     gx, (vocab + gx - 1) / gx, &shape);
        } else {
            w.project(matrix, x, y, 1);
        }
        Values scores(vocab);
        arena.download(y, scores.data(), y.size());
        const auto best = std::max_element(scores.begin(), scores.end()) - scores.begin();
        std::printf("%s best=%td France=%.9g Germany=%.9g margin=%.9g\n", label, best,
                    scores[9338], scores[9564], scores[9338] - scores[9564]);
        if (best != expected_id) throw std::runtime_error("sixth decision changed for fixed input");
        return scores;
    };
    for (bool cpu : {false, true}) {
        const auto hidden = read(capture, cpu ? "257-result_norm.bin" : "native-head.bin", 2048, 1);
        const auto wide = read(capture, cpu ? "256-l_last-39.bin" : "native-39.bin", 8192, 1);
        const auto rows = read(capture, cpu ? "cpu.f32" : "native.f32", vocab, 6);
        const Values expected(rows.end() - vocab, rows.end());
        std::printf("source %s\n", cpu ? "llama.cpp" : "Vulkan");
        const int expected_id = cpu ? 9564 : 9338;
        const auto control = project("original projection", hidden, cpu, expected_id);
        compare("projection replay", control, expected, 0);
        const auto crossed = project("alternate projection", hidden, !cpu, expected_id);
        compare("projection difference", crossed, expected, 0.015);
        arena.upload(residual, wide.data(), residual.size());
        hc.head(head, residual, x);
        Values mixed(2048);
        arena.download(x, mixed.data(), x.size());
        compare("native head mix", mixed, hidden, cpu ? 0.003 : 0);
        if (cpu) {
            const auto replay = project("native mixer and projection", mixed, false, expected_id);
            compare("combined difference", replay, expected, 0.015);
        }
    }
}
