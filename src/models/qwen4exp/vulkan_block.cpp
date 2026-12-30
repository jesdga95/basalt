#include "basalt/models/qwen4exp/vulkan_block.hpp"

namespace basalt::models::qwen4exp {
namespace {
std::string prefix(unsigned layer) { return "blk." + std::to_string(layer) + "."; }

VulkanHc::Weights load_hc(const VulkanWeights& w, const std::string& name) {
    return {w.upload(w.tensor(name + "norm.weight", 0, {8192}), 8192 * sizeof(float)),
            w.q8(name + "down_inject.weight", 8192, 260).data,
            w.q8(name + "up.weight", 256, 8192).data};
}

template<size_t N> std::array<float, N> vector_weight(const VulkanWeights& w, const std::string& name) {
    std::array<float, N> values;
    std::memcpy(values.data(), w.tensor(name, 0, {N}), N * sizeof(float));
    return values;
}
}  // namespace

VulkanWorkspace::VulkanWorkspace(const core::ComputeDevice& gpu, core::VulkanArena& arena,
                                 const std::string& directory, uint32_t capacity)
    : hc(gpu, arena, directory, capacity),
      mixed(arena.allocate(2048ull * capacity * sizeof(float), gpu.alignment)),
      result(arena.allocate(mixed.size(), gpu.alignment)),
      qkvz(arena.allocate(12288ull * capacity * sizeof(float), gpu.alignment)),
      beta_alpha(arena.allocate(64ull * capacity * sizeof(float), gpu.alignment)) {}

VulkanFfn::VulkanFfn(const VulkanWeights& weights, const GgufModel& model, unsigned layer)
    : hc_(load_hc(weights, prefix(layer) + "hc_ffn_")), moe_(model, layer) {}

void VulkanFfn::forward(core::VulkanArena& arena, VulkanWorkspace& work, VulkanWorkspace::Slice residual,
                        uint32_t rows) const {
    mix(work, residual, rows);
    std::array<float, 2048> input, output;
    for (uint32_t t = 0; t < rows; ++t) {
        arena.download(work.mixed, input.data(), sizeof(input), t * sizeof(input));
        moe_.forward(input, output);
        arena.upload(work.result, output.data(), sizeof(output), t * sizeof(output));
    }
    work.hc.combine(work.result);
}

VulkanGdnBlock::VulkanGdnBlock(const core::ComputeDevice& gpu, core::VulkanArena& arena, const GgufModel& model,
                               const std::string& directory, unsigned layer, uint32_t capacity)
    : arena_(arena), weights_(gpu, arena, model, directory),
      hc_(load_hc(weights_, prefix(layer) + "hc_attn_")),
      qkvz_(weights_.q8(prefix(layer) + "attn_qkv_gate.weight", 2048, 12288)),
      beta_alpha_(weights_.q8(prefix(layer) + "ssm_beta_alpha.weight", 2048, 64)),
      out_(weights_.q8(prefix(layer) + "ssm_out.weight", 4096, 2048)),
      filter_(weights_.upload(weights_.tensor(prefix(layer) + "ssm_conv1d.weight", 0, {4, 8192}), 32768 * sizeof(float))),
      gdn_(gpu, arena, directory, capacity, vector_weight<32>(weights_, prefix(layer) + "ssm_a"),
           vector_weight<32>(weights_, prefix(layer) + "ssm_dt.bias"),
           vector_weight<128>(weights_, prefix(layer) + "ssm_norm.weight")),
      ffn_(weights_, model, layer) {}

void VulkanGdnBlock::attention(VulkanWorkspace& work, VulkanWorkspace::Slice residual, uint32_t rows) {
    work.hc.mix(hc_, residual, work.mixed, rows);
    weights_.project(qkvz_, work.mixed, work.qkvz, rows);
    weights_.project(beta_alpha_, work.mixed, work.beta_alpha, rows);
    gdn_.step(work.qkvz, work.beta_alpha, filter_, rows);
    weights_.project(out_, gdn_.output(), work.result, rows);
    work.hc.combine(work.result);
}

void VulkanGdnBlock::forward(VulkanWorkspace& work, VulkanWorkspace::Slice residual, uint32_t rows) {
    attention(work, residual, rows);
    ffn_.forward(arena_, work, residual, rows);
}

}  // namespace basalt::models::qwen4exp
