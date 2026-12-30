#include "vulkan_dispatch.hpp"
#include "basalt/models/qwen4exp/vulkan_block.hpp"
#include "capture.hpp"
#include "models/qwen4exp/vulkan_ple.hpp"

using namespace basalt::models::qwen4exp;
namespace {
template<size_t N> std::array<float, N> vector_weight(const VulkanWeights& w, const char* name) {
    std::array<float, N> values;
    std::memcpy(values.data(), w.tensor(name, 0, {N}), sizeof(values));
    return values;
}

void attention_inputs(const ComputeDevice& gpu, const std::string& dir, const basalt::GgufModel& model,
                      const char* capture) {
    constexpr uint32_t rows = 5;
    VulkanArena arena(64 << 20, gpu.physical, gpu.device, gpu.queue);
    VulkanWeights w(gpu, arena, model, dir);
    auto buffer = [&](size_t width) { return arena.allocate(rows * width * sizeof(float), gpu.alignment); };
    auto load = [&](const char* name, size_t width) { return read(capture, name, width, rows); };
    auto put = [&](auto dst, const Values& data) { arena.upload(dst, data.data(), dst.size()); };
    auto get = [&](auto src) {
        Values data(src.size() / sizeof(float));
        arena.download(src, data.data(), src.size());
        return data;
    };
    auto x = buffer(8192), norm = buffer(8192), down = buffer(260), low = buffer(256);
    auto gate = buffer(8192), mixed = buffer(2048), qkvz = buffer(12288);
    const auto gamma = w.upload(w.tensor("blk.0.hc_attn_norm.weight", 0, {8192}), 8192 * sizeof(float));
    const auto a = w.q8("blk.0.hc_attn_down_inject.weight", 8192, 260);
    const auto b = w.q8("blk.0.hc_attn_up.weight", 256, 8192);
    put(x, load("0-hc_init.bin", 8192));
    const ::Shape shape{4 * rows, 2048, 4, 1e-6f};
    dispatch(gpu, arena, x, gamma, norm, (dir + "/rmsnorm.spv").c_str(), 4 * rows, 1, &shape);
    const auto normalized = load("2-hc_norm-0.bin", 8192);
    compare("attention norm", get(norm), normalized, 1e-6);
    const auto gates = load("3-hc_gate-0.bin", 8192);
    const auto reference = load("4-hc_mixed-0.bin", 2048);
    auto mix = [&] {
        dispatch(gpu, arena, norm, gate, mixed, (dir + "/hc_mix.spv").c_str(), 8, rows);
    };
    for (bool fixed : {false, true}) {
        if (fixed) put(norm, normalized);
        w.project(a, norm, down, rows);
        dispatch(gpu, arena, down, down, low, (dir + "/hc_low.spv").c_str(), 1, rows);
        w.project(b, low, gate, rows);
        compare(fixed ? "fixed norm gate" : "attention gate", get(gate), gates, 0.009);
        mix();
        compare(fixed ? "fixed norm mix" : "recomputed mix", get(mixed), reference, 0.016);
    }
    put(gate, gates);
    mix();
    compare("fixed norm and gate", get(mixed), reference, 1e-6);

    const auto proj = w.q8("blk.0.attn_qkv_gate.weight", 2048, 12288);
    put(mixed, reference);
    w.project(proj, mixed, qkvz, rows);
    const auto projected = load("6-linear_attn_qkvz-0.bin", 12288);
    compare("fixed mix QKVZ", get(qkvz), projected, 0.004);
    const auto filter = w.upload(w.tensor("blk.0.ssm_conv1d.weight", 0, {4, 8192}), 32768 * sizeof(float));
    constexpr size_t history = 3 * 8192;
    auto conv = arena.allocate((history + rows * 12288) * sizeof(float), gpu.alignment);
    const auto state = read(capture, "5-conv_state_at-0.bin", history, 1);
    for (bool fixed : {false, true}) {
        if (fixed) put(qkvz, projected);
        arena.upload(conv, state.data(), history * sizeof(float));
        dispatch(gpu, arena, qkvz, filter, conv, (dir + "/gdn_conv.spv").c_str(), 64, 1, &rows);
        const auto prepared = get(conv);
        Values q, k;
        for (size_t t = 0; t < rows; ++t) {
            auto start = prepared.begin() + history + t * 12288;
            q.insert(q.end(), start, start + 2048);
            k.insert(k.end(), start + 2048, start + 4096);
        }
        compare(fixed ? "fixed QKVZ Q" : "fixed mix Q", q, load("9-q_conv_predelta-0.bin", 2048), fixed ? 1e-6 : 0.009);
        compare(fixed ? "fixed QKVZ K" : "fixed mix K", k, load("10-k_conv_predelta-0.bin", 2048), fixed ? 1e-6 : 0.009);
    }
    VulkanGdn gdn(gpu, arena, dir, rows, vector_weight<32>(w, "blk.0.ssm_a"),
                  vector_weight<32>(w, "blk.0.ssm_dt.bias"), vector_weight<128>(w, "blk.0.ssm_norm.weight"));
    put(qkvz, projected);
    auto ba = buffer(64);
    put(ba, load("11-beta_alpha-0.bin", 64));
    gdn.step(qkvz, ba, filter, rows);
    const auto output = load("19-final_output-0.bin", 4096);
    compare("fixed projections GDN output", get(gdn.output()), output, 2e-6);
    const auto next = read(capture, "16-new_state-0.bin", VulkanGdn::state_size, 1);
    const auto native = get(gdn.state());
    // Vulkan stores [key, head, value], llama.cpp stores [head, value, key].
    Values ordered(next.size());
    for (size_t i = 0; i < 128; ++i)
        for (size_t c = 0; c < 4096; ++c)
            ordered[c * 128 + i] = native[i * 4096 + c];
    compare("fixed projections GDN state", ordered, next, 2e-6);
    auto result = buffer(2048);
    put(gdn.output(), output);
    w.project(w.q8("blk.0.ssm_out.weight", 4096, 2048), gdn.output(), result, rows);
    compare("fixed GDN projection", get(result), load("20-linear_attn_out-0.bin", 2048), 0.009);
}
}  // namespace


// Replay the residual feeding PLE, replacing one stage input at a time.
void qwen4_block0(const ComputeDevice& gpu, const std::string& directory, const char* path, const char* capture) {
    constexpr uint32_t rows = 5;
    auto load = [&](const char* name, size_t width = 2048) { return read(capture, name, width, rows); };
    const auto model = basalt::GgufModel::open(path);
    attention_inputs(gpu, directory, model, capture);
    VulkanArena arena(128 << 20, gpu.physical, gpu.device, gpu.queue);
    VulkanWorkspace work(gpu, arena, directory, rows);
    VulkanGdnBlock layer(gpu, arena, model, directory, 0, rows);
    VulkanWeights weights(gpu, arena, model, directory);
    VulkanFfn ffn(weights, model, 0);
    const auto initial = load("0-hc_init.bin", 8192);
    const auto attention = load("21-hc_combine-0.bin", 8192);
    const auto mixed = load("25-hc_mixed-0.bin");
    const auto final = load("46-l_last-0.bin", 8192);
    auto residual = arena.allocate(initial.size() * sizeof(float), gpu.alignment);
    auto get = [&](VulkanWorkspace::Slice buffer) {
        Values data(buffer.size() / sizeof(float));
        arena.download(buffer, data.data(), buffer.size());
        return data;
    };
    auto set = [&](const Values& data) { arena.upload(residual, data.data(), residual.size()); };
    set(initial);
    layer.reset();
    layer.attention(work, residual, rows);
    compare("attention mix", get(work.mixed), load("4-hc_mixed-0.bin"), 0.016);
    compare("attention output", get(work.result), load("20-linear_attn_out-0.bin"), 0.022);
    compare("attention combine", get(residual), attention, 0.022);
    ffn.forward(arena, work, residual, rows);
    compare("native residual", get(residual), final, 0.014);

    // Follow both incoming residuals through PLE and the first contested router.
    VulkanPle ple(weights, model);
    VulkanGdnBlock next(gpu, arena, model, directory, 1, rows);
    const GgufMoe router(model, 1);
    auto check_route = [&](const char* label) {
        ple.reset();
        next.reset();
        ple.forward(arena, weights, work, residual, std::span(ids).first(rows), 0);
        next.forward(work, residual, rows);
        VulkanPle::Narrow input;
        arena.download(work.mixed, input.data(), sizeof(input), 2 * sizeof(input));
        const auto scores = router.logits(input);
        const auto chosen = GgufMoe::route(scores);
        std::printf("%s token 314 logits 97=%.9g 106=%.9g 181=%.9g eighth=%d\n",
                    label, scores[97], scores[106], scores[181], chosen.ids.back());
        constexpr std::array stable{65, 103, 190, 33, 135, 53, 240};
        const int last = chosen.ids.back();
        if (!std::equal(stable.begin(), stable.end(), chosen.ids.begin()) ||
            (last != 97 && last != 106 && last != 181))
            throw std::runtime_error("unexpected layer 1 route on token 314");
    };
    check_route("computed residual");
    set(final);
    check_route("captured residual");

    set(attention);
    ffn.forward(arena, work, residual, rows);
    compare("fixed attention mix into FFN", get(work.mixed), mixed, 0.015);
    compare("fixed attention residual", get(residual), final, 0.01);

    const GgufMoe moe(model, 0);
    const auto reference_logits = load("26-ffn_moe_logits-0.bin", 256);
    const auto reference_weights = load("31-ffn_moe_weights_norm-0.bin", 8);
    Values weights_used(rows * 8);
    Values routed(mixed.size()), shared(mixed.size()), logits(rows * 256);
    for (size_t t = 0; t < rows; ++t) {
        const std::span<const float, 2048> x(mixed.data() + t * 2048, 2048);
        const auto row = moe.logits(x);
        std::copy(row.begin(), row.end(), logits.begin() + t * 256);
        const auto selected = moe.experts(x, std::span<float, 2048>(routed.data() + t * 2048, 2048),
                                          std::span<float, 2048>(shared.data() + t * 2048, 2048));
        const auto expected = GgufMoe::route(std::span<const float, 256>(reference_logits.data() + t * 256, 256));
        if (selected.ids != expected.ids) throw std::runtime_error("layer 0 expert selection changed");
        std::copy(selected.weights.begin(), selected.weights.end(), weights_used.begin() + t * 8);
    }
    compare("fixed mix router", logits, reference_logits, 1e-5);
    compare("fixed mix weights", weights_used, reference_weights, 1e-5);
    compare("fixed mix routed", routed, load("37-ffn_moe_out-0.bin"), 0.019);
    compare("fixed mix shared", shared, load("44-ffn_shexp_gated-0.bin"), 0.006);
    for (size_t i = 0; i < routed.size(); ++i) routed[i] += shared[i];
    const auto output = load("45-ffn_out-0.bin");
    compare("fixed mix FFN", routed, output, 0.012);
    set(attention);
    ffn.mix(work, residual, rows);
    arena.upload(work.result, output.data(), work.result.size());
    work.hc.combine(work.result);
    compare("fixed attention and FFN", get(residual), final, 0.01);
}
