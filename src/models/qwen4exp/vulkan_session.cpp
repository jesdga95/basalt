#include "basalt/models/qwen4exp/vulkan_session.hpp"

#include "vulkan_ple.hpp"
#include "gguf_session.hpp"

#include <algorithm>
#include <cmath>

namespace basalt::models::qwen4exp {
namespace {
using Slice = VulkanWorkspace::Slice;
using Matrix = VulkanWeights::Matrix;
using Values = std::vector<float>;

Values norm_weight(const VulkanWeights& w, const std::string& name, size_t size) {
    Values v(size);
    std::memcpy(v.data(), w.tensor(name, 0, {size}), size * sizeof(float));
    return v;
}

void normalize(float* x, const float* gamma, int n) {
    double ss = 0;
    for (int i = 0; i < n; ++i) ss += double(x[i]) * x[i];
    const float scale = float(1 / std::sqrt(ss / n + 1e-6));
    for (int i = 0; i < n; ++i) x[i] *= scale * gamma[i];
}

}  // namespace

VulkanPle::VulkanPle(const VulkanWeights& w, const GgufModel& model)
    : table(model), key(w.q8("blk.1.ple_key.weight", 2048, 8192)),
      value(w.q8("blk.1.ple_value.weight", 2048, 2048)),
      kn(norm_weight(w, "blk.1.ple_norm_key.weight", 8192)),
      qn(norm_weight(w, "blk.1.ple_norm_query.weight", 8192)),
      cn(norm_weight(w, "blk.1.ple_norm_conv.weight", 8192)), filter(4 * 8192), history(9 * 8192) {
    const auto* bytes = w.tensor("blk.1.ple_conv1d.weight", 30, {4, 8192});
    dequantize_bf16(bytes, filter.data(), int(filter.size()));
}

void VulkanPle::reset() {
    prev = {-1, -1};
    std::fill(history.begin(), history.end(), 0);
}

void VulkanPle::update(Wide& k, Wide& q, const Narrow& v, size_t position) {
    Narrow gated;
    const size_t slot = position % 9;
    for (int h = 0; h < 8192; h += 2048) {
        normalize(k.data() + h, kn.data() + h, 2048);
        normalize(q.data() + h, qn.data() + h, 2048);
        double dot = 0;
        for (int j = h; j < h + 2048; ++j) dot += double(q[j]) * k[j];
        const double s = dot / std::sqrt(2048.);
        const double z = s == 0 ? 0 : std::copysign(std::sqrt(std::max(std::abs(s), 1e-6)), s);
        const float gate = float(1 / (1 + std::exp(-z)));
        for (int j = 0; j < 2048; ++j) gated[j] = gate * v[j];
        normalize(gated.data(), cn.data() + h, 2048);
        for (int j = 0; j < 2048; ++j) {
            const int c = h + j;
            float conv = gated[j] * filter[c * 4 + 3];
            for (int b = 0; b < 3; ++b)
                conv += history[((slot + 3 * b) % 9) * 8192 + c] * filter[c * 4 + b];
            history[slot * 8192 + c] = gated[j];
            k[c] = gate * v[j];
            q[c] = conv / (1 + std::exp(-conv));
        }
    }
}

void VulkanPle::forward(core::VulkanArena& arena, const VulkanWeights& w, VulkanWorkspace& work, Slice residual,
                        std::span<const int32_t> tokens, uint32_t start) {
    const auto rows = uint32_t(tokens.size());
    std::array<float, 2048> emb;
    for (size_t t = 0; t < rows; ++t) {
        table.gather(tokens[t], prev, emb);
        prev = {prev[1], tokens[t]};
        arena.upload(work.mixed, emb.data(), sizeof(emb), t * sizeof(emb));
    }
    w.project(key, work.mixed, work.qkvz, rows);
    w.project(value, work.mixed, work.result, rows);
    std::array<float, 8192> k, x, q;
    std::array<float, 2048> v;
    for (size_t t = 0; t < rows; ++t) {
        arena.download(work.qkvz, k.data(), sizeof(k), t * sizeof(k));
        arena.download(work.result, v.data(), sizeof(v), t * sizeof(v));
        arena.download(residual, x.data(), sizeof(x), t * sizeof(x));
        q = x;
        update(k, q, v, start + t);
        for (size_t i = 0; i < x.size(); ++i) x[i] += k[i] + q[i];
        arena.upload(residual, x.data(), sizeof(x), t * sizeof(x));
    }
}

namespace {
void prepare(float* x, const Values& gamma, uint32_t position) {
    normalize(x, gamma.data(), 256);
    for (int j = 0; j < 32; ++j) {
        const double theta = position * std::pow(1e7, -j / 32.);
        const float a = x[j], b = x[j + 32];
        x[j] = float(a * std::cos(theta) - b * std::sin(theta));
        x[j + 32] = float(a * std::sin(theta) + b * std::cos(theta));
    }
}

// Every visible block and the unpooled tail fit the indexer's top-k in this context.
struct Qsa {
    VulkanHc::Weights hc;
    Matrix q, k, v, out;
    Values qn, kn;
    Slice cache;
    VulkanFfn ffn;

    Qsa(const VulkanWeights& w, const GgufModel& model, core::VulkanArena& arena,
        unsigned layer, const std::string& p)
        : hc{w.upload(w.tensor(p + "hc_attn_norm.weight", 0, {8192}), 32768),
             w.q8(p + "hc_attn_down_inject.weight", 8192, 260).data,
             w.q8(p + "hc_attn_up.weight", 256, 8192).data},
          q(w.q8(p + "attn_q.weight", 2048, 8192)), k(w.q8(p + "attn_k.weight", 2048, 512)),
          v(w.q8(p + "attn_v.weight", 2048, 512)), out(w.q8(p + "attn_output.weight", 4096, 2048)),
          qn(norm_weight(w, p + "attn_q_norm.weight", 256)), kn(norm_weight(w, p + "attn_k_norm.weight", 256)),
          cache(arena.allocate(VulkanSession::context * 1024 * sizeof(float))), ffn(w, model, layer) {}

    void forward(const core::ComputeDevice& gpu, core::VulkanArena& arena, const VulkanWeights& w,
                 VulkanWorkspace& work, Slice residual, const std::string& shader, uint32_t start, uint32_t rows) {
        work.hc.mix(hc, residual, work.mixed, rows);
        w.project(q, work.mixed, work.qkvz, rows);
        const auto keys = arena.slice(work.result, 0, 512 * rows * sizeof(float));
        const auto values = arena.slice(work.result, keys.size(), keys.size());
        w.project(k, work.mixed, keys, rows);
        w.project(v, work.mixed, values, rows);
        std::array<float, 8192> query;
        std::array<float, 1024> kv;
        for (uint32_t t = 0; t < rows; ++t) {
            arena.download(work.qkvz, query.data(), sizeof(query), t * sizeof(query));
            arena.download(keys, kv.data(), 2048, t * 2048);
            arena.download(values, kv.data() + 512, 2048, t * 2048);
            for (int h = 0; h < 16; ++h) prepare(query.data() + h * 512, qn, start + t);
            for (int h = 0; h < 2; ++h) prepare(kv.data() + h * 256, kn, start + t);
            arena.upload(work.qkvz, query.data(), sizeof(query), t * sizeof(query));
            arena.upload(cache, kv.data(), sizeof(kv), (start + t) * sizeof(kv));
        }
        const auto attended = arena.slice(work.qkvz, rows * 8192 * sizeof(float), rows * 4096 * sizeof(float));
        const auto queries = arena.slice(work.qkvz, 0, rows * 8192 * sizeof(float));
        dispatch(gpu, arena, queries, cache, attended, shader.c_str(), 16, rows, &start);
        w.project(out, attended, work.result, rows);
        work.hc.combine(work.result);
        ffn.forward(arena, work, residual, rows);
    }
};
}  // namespace

struct VulkanSession::Impl {
    const core::ComputeDevice& gpu;
    core::VulkanArena& arena;
    std::string shader;
    VulkanWeights weights;
    VulkanWorkspace work;
    VulkanPle ple;
    std::vector<VulkanGdnBlock> recurrent;
    std::vector<Qsa> attention;
    const uint8_t* embeddings;
    VulkanHc::Weights head;
    Matrix output;
    Slice residual, logits;
    uint32_t position = 0;

    Impl(const core::ComputeDevice& device, core::VulkanArena& storage, const GgufModel& model, const std::string& dir)
        : gpu(device), arena(storage), shader(dir + "/qsa_short.spv"), weights(gpu, arena, model, dir),
          work(gpu, arena, dir, chunk), ple(weights, model),
          embeddings(weights.tensor("token_embd.weight", 8, {2048, vocab})),
          head{weights.upload(weights.tensor("output_hc_norm.weight", 0, {8192}), 32768),
               weights.q8("output_hc_down.weight", 8192, 256).data, weights.q8("output_hc_up.weight", 256, 8192).data},
          output(weights.q8("output.weight", 2048, vocab)), residual(arena.allocate(chunk * 32768)),
          logits(arena.allocate(vocab * sizeof(float))) {
        for (unsigned i = 0; i < 40; ++i) {
            if (i % 4 == 3) attention.emplace_back(weights, model, arena, i, "blk." + std::to_string(i) + ".");
            else recurrent.emplace_back(gpu, arena, model, dir, i, chunk);
        }
    }

    void append(std::span<const int32_t> tokens) {
        const auto rows = uint32_t(tokens.size());
        std::array<float, 8192> x;
        for (size_t t = 0; t < rows; ++t) {
            const auto* row = embeddings + size_t(tokens[t]) * 2176;
            for (int b = 0; b < 64; ++b) dequantize_q8_0(row + b * 34, x.data() + b * 32);
            for (int h = 1; h < 4; ++h) std::copy_n(x.data(), 2048, x.data() + h * 2048);
            arena.upload(residual, x.data(), sizeof(x), t * sizeof(x));
        }
        for (unsigned i = 0, r = 0; i < 40; ++i) {
            if (i == 1) ple.forward(arena, weights, work, residual, tokens, position);
            if (i % 4 == 3) attention[i / 4].forward(gpu, arena, weights, work, residual, shader, position, rows);
            else recurrent[r++].forward(work, residual, rows);
        }
        position += rows;
    }
};

VulkanSession::VulkanSession(const core::ComputeDevice& gpu, core::VulkanArena& arena, const GgufModel& model,
                             const std::string& directory) {
    GgufSessionConfig::validate(model);
    impl_ = std::make_unique<Impl>(gpu, arena, model, directory);
}

VulkanSession::~VulkanSession() = default;

void VulkanSession::reset() {
    for (auto& layer : impl_->recurrent) layer.reset();
    impl_->position = 0;
    impl_->ple.reset();
}

std::vector<float> VulkanSession::forward(std::span<const int32_t> tokens) {
    auto& s = *impl_;
    if (tokens.empty() || tokens.size() > context - s.position)
        throw std::out_of_range("invalid Qwen4 context length");
    for (int32_t id : tokens)
        if (id < 0 || uint32_t(id) >= vocab) throw std::out_of_range("invalid Qwen4 token");
    while (tokens.size() > chunk) {
        s.append(tokens.first(chunk));
        tokens = tokens.subspan(chunk);
    }
    s.append(tokens);
    s.work.hc.head(s.head, s.arena.slice(s.residual, (tokens.size() - 1) * 32768, 32768), s.work.mixed);
    s.weights.project(s.output, s.work.mixed, s.logits, 1);
    Values y(vocab);
    s.arena.download(s.logits, y.data(), s.logits.size());
    return y;
}

}  // namespace basalt::models::qwen4exp
