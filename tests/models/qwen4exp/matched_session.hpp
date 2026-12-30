#pragma once

#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/gguf_weights.hpp"
#include "greedy_fixture.hpp"
#include "matched_attention.hpp"
#include "matched_vision.hpp"
#include "matched_math.hpp"
#include "matched_moe.hpp"
#ifdef ANDESITE_HOT_EXPERTS
#include "matched_residency.hpp"
#endif
#include "vision/cpu_pool.hpp"
#include "matched_q8_tiles.hpp"
#include "models/qwen4exp/gguf_ple.hpp"

#include <functional>
#include <initializer_list>
#include <type_traits>
#include <utility>
#include <variant>

namespace basalt::models::qwen4exp::matched {

inline constexpr uint32_t prompt_chunk = 12;
inline constexpr size_t gdn_row = 8192 + 64;
inline constexpr size_t gdn_bank_bytes = (GgufSessionConfig::state_size + 4096) * sizeof(float);

inline uint32_t projection_rows(uint32_t inner, uint32_t cols, size_t elements) {
    if ((inner != 2048 && inner != 4096) || !cols || cols % 8 || !elements || elements % inner ||
        elements / inner > prompt_chunk || elements / inner * cols > GgufSessionConfig::vocab)
        throw std::logic_error("invalid prompt projection shape");
    return uint32_t(elements / inner);
}

// Model logic shared between the Vulkan and HIP parity fixtures.
template<class Device>
class Session {
    using Arena = typename Device::Arena;
    using Weights = GgufWeights<Arena>;
    using Matrix = typename Weights::Matrix;
    using Slice = typename Arena::Slice;
    using Values = std::vector<float>;
    using Token = std::array<float, 2048>;

    static Values weight(const Weights& w, const std::string& name, size_t n) {
        Values result(n);
        std::memcpy(result.data(), w.tensor(name, 0, {n}), n * sizeof(float));
        return result;
    }

    // Stack independent output rows once at load time. All parts consume the
    // same token, so the packed dot and reduction order within each row stay intact.
    static Matrix joined(const Weights& w, Device& gpu, uint64_t alignment,
                         std::initializer_list<std::pair<std::string, uint32_t>> parts, uint32_t inner = 2048) {
        auto& arena = gpu.arena;
        const uint64_t stride = inner / 32 * 34;
        uint32_t rows = 0;
        for (const auto& part : parts) rows += part.second;
        auto data = arena.allocate(rows * stride, alignment);
        uint64_t offset = 0;
        for (const auto& [name, count] : parts) {
            const auto* src = w.tensor(name, GGML_TYPE_Q8_0, {inner, count});
            if (gpu.tiled)
                upload_q8_tiles(arena, data, offset, std::as_bytes(std::span(src, count * stride)), inner, count);
            else
                arena.upload(data, src, count * stride, offset);
            offset += count * stride;
        }
        return {data, inner, rows};
    }

    struct Mixer {
        Values gamma;
        uint32_t rows;
        const uint8_t* down;
        const uint8_t* up;

        Mixer(const Weights& w, const std::string& prefix, bool head = false)
            : gamma(weight(w, prefix + "norm.weight", 8192)),
              rows(head ? 256 : 260),
              down(w.tensor(prefix + (head ? "down.weight" : "down_inject.weight"), GGML_TYPE_Q8_0, {8192, rows})),
              up(w.tensor(prefix + "up.weight", GGML_TYPE_Q8_0, {256, 8192})) {}

        __attribute__((target("avx2,fma"))) Token mix(const Values& x, std::array<float, 4>& inject) const {
            Values z(x.size());
            for (size_t h = 0; h < x.size(); h += 2048) {
                const float scale = scale1(x.data() + h, 2048);
                for (size_t j = h; j < h + 2048; ++j) z[j] = x[j] * scale * gamma[j];
            }
            Values low(rows);
            mixer_down(down, std::span<const float, 8192>(z), low);
            const bool head = low.size() == 256;
            if (!head)
                for (int h = 0; h < 4; ++h) inject[h] = 2.f * sigmoid(low[256 + h] * .25f);
            low.resize(256);
            for (auto& v : low) v *= .25f;
            silu_channels(low.data(), 256);
            std::array<float, 8192> gate;
            mixer_gate(up, std::span<const float, 256>(low), gate);
            Token result{};
            for (size_t i = 0; i < z.size(); ++i) {
                auto& v = result[i % 2048];
                const float g = gate[i];
                v = head ? v + z[i] * g : std::fma(z[i], g, v);
            }
            for (auto& v : result) v *= .25f;
            return result;
        }
    };

    static void combine(Values& residual, std::span<const float> block, const std::array<float, 4>& inject) {
        for (size_t i = 0; i < residual.size(); ++i) residual[i] += block[i % 2048] * inject[i / 2048];
    }

    struct Gdn {
        Matrix inputs, out;
        Values a, dt, gamma, filter, history, saved_history;
        Slice state;
        uint32_t bank = 0;

        Gdn(const Weights& w, const std::string& p, Device& gpu, uint64_t alignment, bool draft)
            : inputs(joined(w, gpu, alignment, {{p + "attn_qkv_gate.weight", 12288},
                                                   {p + "ssm_beta_alpha.weight", 64}})),
              out(joined(w, gpu, alignment, {{p + "ssm_out.weight", 2048}}, 4096)),
              a(weight(w, p + "ssm_a", 32)), dt(weight(w, p + "ssm_dt.bias", 32)),
              gamma(weight(w, p + "ssm_norm.weight", 128)), filter(32768), history(24576),
              saved_history(draft ? history.size() : 0),
              state(gpu.arena.allocate(gdn_bank_bytes * (draft ? 2 : 1), alignment)) {
            std::memcpy(filter.data(), w.tensor(p + "ssm_conv1d.weight", 0, {4, 8192}), filter.size() * sizeof(float));
        }

        Slice active(Device& gpu) const {
            return gpu.arena.slice(state, bank * gdn_bank_bytes, gdn_bank_bytes);
        }

        void restore() {
            bank ^= 1;
            history.swap(saved_history);
        }

        // Decode can overlap the history taps with its input projection.
        __attribute__((target("avx2,fma"))) void prepare(Device& gpu, std::span<float>& raw,
                std::span<float> prepared, Values& single, std::span<const float> x = {}) {
            auto previous = [&](int c) {
                float sum = 0;
                for (int tap = 0; tap < 3; ++tap) sum += history[tap * 8192 + c] * filter[4 * c + tap];
                return sum;
            };
            // Overlap the three history taps when the backend offers a submit callback.
            auto convolve = [&]() noexcept {
                for (int c = 0; c < 8192; ++c) prepared[c] = previous(c);
            };
            constexpr bool overlap = requires { gpu.apply(inputs, x, convolve); };
            if constexpr (overlap) {
                if (raw.empty()) {
                    single = gpu.apply(inputs, x, convolve);
                    raw = single;
                } else {
                    convolve();
                }
                for (int c = 0; c < 8192; ++c) prepared[c] += raw[c] * filter[4 * c + 3];
            } else {
                if (raw.empty()) {
                    single = gpu.apply(inputs, x);
                    raw = single;
                }
                for (int c = 0; c < 8192; ++c) prepared[c] = previous(c) + raw[c] * filter[4 * c + 3];
            }
            auto gates = std::span(prepared).subspan(8192);
            std::copy_n(raw.begin() + 12288, 64, gates.begin());
            silu_channels(prepared.data());
            for (int i = 0; i < 4096; i += 128) {
                const float scale = scale1(prepared.data() + i, 128, 1e-6f / 128);
                for (int j = i; j < i + 128; ++j) prepared[j] = prepared[j] * scale * (1.f / std::sqrt(128.f));
            }
            for (int h = 0; h < 32; ++h) {
                const float alpha = gates[32 + h] + dt[h];
                gates[h] = sigmoid(gates[h]);
                gates[32 + h] = std::exp(a[h] * (alpha > 20 ? alpha : std::log1p(std::exp(alpha))));
            }
        }

        void advance(std::span<const float> raw) noexcept {
            std::memmove(history.data(), history.data() + 8192, 16384 * sizeof(float));
            std::copy_n(raw.begin(), 8192, history.begin() + 16384);
        }

        static void activate_gate(std::span<float> raw) noexcept {
            for (auto& gate : raw.subspan(8192, 4096)) gate = sigmoid(gate);
        }

        template<bool activated>
        __attribute__((target("avx2,fma"))) void normalize(std::span<const float> raw, std::span<float> y) const {
            for (int i = 0; i < 4096; i += 128) {
                const float scale = scale1(y.data() + i, 128);
                for (int j = 0; j < 128; ++j) {
                    const float gate = raw[8192 + i + j];
                    y[i + j] = y[i + j] * scale * gamma[j] * (activated ? gate : sigmoid(gate));
                }
            }
        }

        __attribute__((target("avx2,fma"))) void recur(Device& gpu, std::span<float> raw,
                std::span<float> y, std::span<const float> x = {}) {
            Values prepared(gdn_row), single;
            prepare(gpu, raw, prepared, single, x);
            auto idle = []() noexcept {};
            constexpr bool overlap = requires { gpu.apply(inputs, x, idle); };
            if constexpr (overlap) {
                gpu.delta(prepared, active(gpu), y, [&]() noexcept {
                    advance(raw);
                    activate_gate(raw);
                });
            } else {
                advance(raw);
                gpu.delta(prepared, active(gpu), y);
            }
            normalize<overlap>(raw, y);
        }

        template<bool verify = false>
        void chunk(Device& gpu, std::span<float> raw, std::span<float> y, size_t rows) {
            Values prepared(rows * gdn_row), single;
            for (size_t t = 0; t < rows; ++t) {
                auto row = raw.subspan(t * inputs.cols, inputs.cols);
                prepare(gpu, row, std::span(prepared).subspan(t * gdn_row, gdn_row), single);
                if constexpr (verify)
                    if (t == 1) std::copy(history.begin(), history.end(), saved_history.begin());
                advance(row);
            }
            auto activate = [&]() noexcept {
                for (size_t t = 0; t < rows; ++t)
                    activate_gate(raw.subspan(t * inputs.cols, inputs.cols));
            };
            if constexpr (verify) gpu.delta_verify(prepared, state, y, bank, activate);
            else gpu.delta_chunk(prepared, active(gpu), y, uint32_t(rows), activate);
            for (size_t t = 0; t < rows; ++t)
                normalize<true>(raw.subspan(t * inputs.cols, inputs.cols), y.subspan(t * 4096, 4096));
        }

        Values step(Device& gpu, const Token& x) {
            Values y(4096);
            recur(gpu, {}, y, x);
            return gpu.apply(out, y);
        }
    };

    struct Qsa {
        Matrix qkv, out;
        Values qn, kn, cache;
        int stride;
        Index index;
        Index::Tail saved_tail;

        Qsa(const Weights& w, const std::string& p, Device& gpu, uint64_t alignment, unsigned cells)
            : qkv(joined(w, gpu, alignment, {{p + "attn_q.weight", 8192}, {p + "attn_k.weight", 512},
                                               {p + "attn_v.weight", 512}})),
              out(joined(w, gpu, alignment, {{p + "attn_output.weight", 2048}}, 4096)),
              qn(weight(w, p + "attn_q_norm.weight", 256)), kn(weight(w, p + "attn_k_norm.weight", 256)),
              cache(cells * 1024), stride(int(cells)), index(w, p, cells) {}

        Values step(Device& gpu, const Token& x, int position, const int32_t* coords) {
            auto query = gpu.apply(qkv, x);
            append_kv(query.data() + 8192, cache.data(), position, kn.data(), coords, stride);
            index.append(x.data(), position, coords);
            Values y(4096);
            attend(query.data(), cache.data(), y.data(), position, qn.data(), false, coords, stride,
                   index.select(x.data(), position, coords));
            return gpu.apply(out, y);
        }

        void restore(int position) {
            // The proposed key and any pooled block it completed are outside
            // the committed prefix. Both slots are rewritten before reuse.
            index.restore(saved_tail);
            for (int c = 0; c < 512; ++c) cache[(512 + c) * stride + position] = 0;
        }
    };

    struct Draft {
        Mixer attention, ffn, head;
        Qsa block;
        MatchedMoe experts;
        Values enorm, hnorm;
        Matrix projection;
        Values hidden, pending_hidden, saved_history;
        std::array<int32_t, 2> saved_prev{};
        int32_t pending = -1;
        size_t tried = 0, accepted = 0, reused = 0;

        Draft(const Weights& w, Device& gpu, const GgufModel& model, uint64_t alignment, unsigned cells)
            : attention(w, "blk.40.hc_attn_"), ffn(w, "blk.40.hc_ffn_"), head(w, "blk.40.nextn.hc_head_", true),
              block(w, "blk.40.", gpu, alignment, cells), experts(model, 40),
              enorm(weight(w, "blk.40.nextn.enorm.weight", 2048)),
              hnorm(weight(w, "blk.40.nextn.hnorm.weight", 8192)),
              projection(joined(w, gpu, alignment, {{"blk.40.nextn.eh_proj.weight", 2048}}, 4096)),
              saved_history(9 * 8192) {}
    };

    struct Layer {
        Mixer attention, ffn;
        MatchedMoe experts;
        std::variant<Gdn, Qsa> block;

        Layer(const Weights& w, const GgufModel& model, unsigned i, const std::string& p,
              Device& gpu, uint64_t alignment, unsigned cells, bool draft)
            : attention(w, p + "hc_attn_"), ffn(w, p + "hc_ffn_"), experts(model, i),
              block(i % 4 == 3 ? std::variant<Gdn, Qsa>(std::in_place_type<Qsa>, w, p, gpu, alignment, cells) :
                    std::variant<Gdn, Qsa>(std::in_place_type<Gdn>, w, p, gpu, alignment, draft)) {}
    };

    Device gpu;
    GgufPle table;
    Matrix kv, output;
    Values kn, qn, cn, filter, history;
    Mixer head;
    const uint8_t* embeddings;
    std::vector<Layer> layers;
#ifdef ANDESITE_HOT_EXPERTS
    // Destroy the loader before the layers and device it borrows.
    Residency<Device> residency;
#endif
    std::array<int32_t, 2> prev{};
    unsigned position = 0;
    std::unique_ptr<Draft> draft;

public:
    const unsigned context;
    Picture picture;
    auto image_encoder() { return gpu.image_encoder(); }

    Session(const typename Device::Context& device, Arena& arena, const GgufModel& model, const std::string& dir,
            unsigned cells = GgufSessionConfig::context, bool speculate = false)
        : Session(device, arena, model, dir, Weights(arena, model, device.alignment), cells, speculate) {}

    Session(const typename Device::Context& device, Arena& arena, const GgufModel& model,
            const std::string& dir, const Weights& w, unsigned cells, bool speculate = false)
        : gpu(device, arena, dir), table(model), kv(joined(w, gpu, device.alignment,
              {{"blk.1.ple_key.weight", 8192}, {"blk.1.ple_value.weight", 2048}})),
          output(joined(w, gpu, device.alignment, {{"output.weight", GgufSessionConfig::vocab}})),
          kn(weight(w, "blk.1.ple_norm_key.weight", 8192)), qn(weight(w, "blk.1.ple_norm_query.weight", 8192)),
          cn(weight(w, "blk.1.ple_norm_conv.weight", 8192)), filter(32768), history(9 * 8192),
          head(w, "output_hc_", true), embeddings(w.tensor("token_embd.weight", 8, {2048, GgufSessionConfig::vocab})),
          context(cells) {
        GgufSessionConfig::validate(model);
        if (context < GgufSessionConfig::context || context > max_context || context % 256)
            throw std::invalid_argument("invalid matched context");
        if (context > GgufSessionConfig::context) {
            core::ModelGeometry geometry;
            geometry_from_meta(model.meta(), geometry);
            const auto* limit = model.meta().get("qwen4exp.context_length");
            if (!limit || limit->u < context || geometry.idx_top_k != 2048 || geometry.idx_block != 4 ||
                geometry.idx_q_heads != 4 || geometry.idx_key_dim != 128)
                throw std::invalid_argument("unsupported sparse attention geometry");
        }
        dequantize_bf16(w.tensor("blk.1.ple_conv1d.weight", 30, {4, 8192}), filter.data(), int(filter.size()));
        layers.reserve(40);
        for (unsigned i = 0; i < 40; ++i)
            layers.emplace_back(w, model, i, "blk." + std::to_string(i) + ".", gpu, device.alignment, context, speculate);
        if (speculate) draft = std::make_unique<Draft>(w, gpu, model, device.alignment, context);
        reset();
    }

#ifdef ANDESITE_HOT_EXPERTS
    size_t resident_calls() const { return residency.calls(); }
#endif

    void reset() {
#ifdef ANDESITE_HOT_EXPERTS
        residency.reset();
#endif
        picture = {};
        if (draft) {
            draft->hidden.clear();
            draft->pending_hidden.clear();
            draft->pending = -1;
        }
        position = 0;
        prev = {-1, -1};
        std::fill(history.begin(), history.end(), 0);
        const Values zero(GgufSessionConfig::state_size);
        for (auto& layer : layers) {
            if (auto* g = std::get_if<Gdn>(&layer.block)) {
                g->bank = 0;
                gpu.arena.upload(g->state, zero.data(), zero.size() * sizeof(float));
                std::fill(g->history.begin(), g->history.end(), 0);
            }
        }
    }

    void embedding(int32_t id, Values& x, unsigned pos) {
        Token emb;
        table.gather(id, prev, emb);
        prev = {prev[1], id};
        auto k = gpu.apply(kv, emb);
        auto q = x;
        update(k.data(), q.data(), k.data() + 8192, pos, kn.data(), qn.data(), cn.data(), filter.data(), history.data());
        for (size_t j = 0; j < x.size(); ++j) x[j] += k[j] + q[j];
    }

    void load_token(int32_t id, Values& x, size_t cell) const {
        if (id < 0 || unsigned(id) >= GgufSessionConfig::vocab) throw std::out_of_range("invalid token");
        const auto* row = embeddings + size_t(id) * 2176;
        if (cell >= picture.start && cell - picture.start < picture.rows.size() / 2048)
            std::copy_n(picture.rows.data() + (cell - picture.start) * 2048, 2048, x.data());
        else
            for (int b = 0; b < 64; ++b) dequantize_q8_0(row + b * 34, x.data() + b * 32);
        for (int h = 1; h < 4; ++h) std::copy_n(x.data(), 2048, x.data() + h * 2048);
    }

private:
    Values draft_step(int32_t token, unsigned pos, bool propose) {
        auto& next = *draft;
        Values input(4 * 4096), embedding_row(8192);
        load_token(token, embedding_row, pos + 1);
        const float es = scale1(embedding_row.data(), 2048);
        const float hs = scale1(next.hidden.data(), 8192);
        for (size_t h = 0; h < 4; ++h)
            for (size_t j = 0; j < 2048; ++j) {
                input[h * 4096 + j] = embedding_row[j] * es * next.enorm[j];
                input[h * 4096 + 2048 + j] = next.hidden[h * 2048 + j] * hs * next.hnorm[h * 2048 + j];
            }
        auto residual = gpu.batch(next.projection, input);
        std::array<float, 4> inject{};
        const auto mixed = next.attention.mix(residual, inject);
        if (!propose) {
            auto qkv = gpu.apply(next.block.qkv, mixed);
            append_kv(qkv.data() + 8192, next.block.cache.data(), pos, next.block.kn.data(), nullptr, context);
            next.block.index.append(mixed.data(), pos, nullptr);
            return {};
        }
        combine(residual, next.block.step(gpu, mixed, pos, nullptr), inject);
        const auto ffn = next.ffn.mix(residual, inject);
        Token result;
        next.experts.forward(ffn, result, false);
        combine(residual, result, inject);
        return gpu.apply(output, next.head.mix(residual, inject));
    }

    void discard_proposal() {
        draft->pending = -1;
        prev = draft->saved_prev;
        history.swap(draft->saved_history);
        for (auto& layer : layers)
            if (auto* g = std::get_if<Gdn>(&layer.block)) g->restore();
            else std::get<Qsa>(layer.block).restore(position);
    }

    // A chunk is layer-major. Only the independent mixers, attention reads
    // and expert evaluations may run out of order. State advances in token order.
    template<bool verify = false>
    Values prompt(std::span<const int32_t> ids, const std::function<bool()>& cancelled) {
        std::array<float, 4> head_inject{};
        const bool prepare_draft = draft && picture.rows.empty();
        while (!ids.empty()) {
            // Keep the last two chunks balanced instead of stranding one token.
            const size_t n = ids.size() > prompt_chunk && ids.size() < 2 * prompt_chunk
                                 ? (ids.size() + 1) / 2 : std::min<size_t>(prompt_chunk, ids.size());
            const bool index_prefill = !verify && n > 1;
            std::vector<Values> x(n, Values(8192));
            std::vector<std::array<float, 4>> inject(n);
            Values input(n * 2048), y(n * 4096);
            for (size_t t = 0; t < n; ++t) load_token(ids[t], x[t], position + t);
            auto parallel = [n](auto fn) {
                vision::vision_parallel_for(int(n), int(n), [&](int lo, int hi) {
                    for (int t = lo; t < hi; ++t) fn(size_t(t));
                });
            };
            for (size_t i = 0; i < layers.size(); ++i) {
                if (cancelled && cancelled()) return {};
                auto& layer = layers[i];
                if (i == 1)
                    for (size_t t = 0; t < n; ++t) {
                        if constexpr (verify) {
                            if (t == 1) {
                                draft->saved_prev = prev;
                                std::copy(history.begin(), history.end(), draft->saved_history.begin());
                            }
                        }
                        embedding(ids[t], x[t], position + t);
                    }
                parallel([&](size_t t) {
                    const auto mixed = layer.attention.mix(x[t], inject[t]);
                    std::copy(mixed.begin(), mixed.end(), input.begin() + t * 2048);
                });
                auto* g = std::get_if<Gdn>(&layer.block);
                auto* q = std::get_if<Qsa>(&layer.block);
                const auto matrix = g ? g->inputs : q->qkv;
                auto raw = gpu.batch(matrix, input);
                if (g) {
                    if constexpr (verify) {
                        g->template chunk<true>(gpu, raw, y, n);
                    } else if constexpr (requires { gpu.delta_chunk(raw, g->state, y, uint32_t(n), []() noexcept {}); }) {
                        g->chunk(gpu, raw, y, n);
                    } else {
                        for (size_t t = 0; t < n; ++t) {
                            auto row = std::span(raw).subspan(t * matrix.cols, matrix.cols);
                            g->recur(gpu, row, std::span(y).subspan(t * 4096, 4096));
                        }
                    }
                } else {
                    for (size_t t = 0; t < n; ++t) {
                        if constexpr (verify)
                            if (t == 1) q->saved_tail = q->index.checkpoint();
                        q->index.append(input.data() + t * 2048, position + t,
                                        picture.rotary(position + t), index_prefill);
                        append_kv(raw.data() + t * matrix.cols + 8192, q->cache.data(), position + t, q->kn.data(),
                                  picture.rotary(position + t), q->stride);
                    }
                    parallel([&](size_t t) {
                        attend(raw.data() + t * matrix.cols, q->cache.data(), y.data() + t * 4096,
                               position + t, q->qn.data(), !verify, picture.rotary(position + t), q->stride,
                               q->index.select(input.data() + t * 2048, position + t,
                                               picture.rotary(position + t), index_prefill));
                    });
                }
                auto projected = gpu.batch(g ? g->out : q->out, y);
                const auto finish = [&](size_t t) {
                    // Only the last position reaches the vocabulary head.
                    if (!prepare_draft && i + 1 == layers.size() && t + 1 != ids.size()) return;
                    combine(x[t], std::span(projected).subspan(t * 2048, 2048), inject[t]);
                    auto ffn = layer.ffn.mix(x[t], inject[t]);
                    Token result;
                    MatchedMoe::Batch* resident = nullptr;
#ifdef ANDESITE_HOT_EXPERTS
                    if constexpr (verify) resident = residency.get(i);
#endif
                    [[maybe_unused]] const auto route =
                        layer.experts.forward(ffn, result, !verify && i + 1 < layers.size(), nullptr, resident);
#ifdef ANDESITE_HOT_EXPERTS
                    if constexpr (!verify) residency.observe(i, route);
#endif
                    combine(x[t], result, inject[t]);
                };
                if constexpr (verify) {
                    // Resident experts share the device's staging buffers.
                    finish(0);
                    finish(1);
                } else {
                    parallel(finish);
                }
            }
            if constexpr (verify) {
                ++position;
                ++draft->tried;
                draft->hidden = std::move(x[0]);
                auto logits = gpu.apply(output, head.mix(draft->hidden, head_inject));
                if (qwen4_greedy(logits) == ids[1]) {
                    ++draft->accepted;
                    draft->pending = ids[1];
                    draft->pending_hidden = std::move(x[1]);
                } else {
                    discard_proposal();
                }
                return logits;
            }
            if (prepare_draft) {
                for (size_t t = 0; t < n; ++t) {
                    if (!draft->hidden.empty()) draft_step(ids[t], position + t - 1, false);
                    draft->hidden = std::move(x[t]);
                }
            }
            position += n;
            ids = ids.subspan(n);
            if (ids.empty()) {
#ifdef ANDESITE_HOT_EXPERTS
                residency.start(gpu, layers);
#endif
                const auto& last = prepare_draft ? draft->hidden : x.back();
                return gpu.apply(output, head.mix(last, head_inject));
            }
        }
        throw std::logic_error("empty prompt");
    }

public:
    void report_drafting() const {
        if (draft)
            log::info("basalt qwen4", "draft accepted %zu of %zu proposals, reused %zu",
                      draft->accepted, draft->tried, draft->reused);
    }

    Values forward(std::span<const int32_t> tokens, const std::function<bool()>& cancelled = {}) {
        if (tokens.empty() || tokens.size() > context - position)
            throw std::out_of_range("invalid parity context");
        if (cancelled && cancelled()) return {};
        if (draft && draft->pending >= 0) {
            if (tokens.size() == 1 && tokens.front() == draft->pending) {
                draft_step(draft->pending, position - 1, false);
                draft->pending = -1;
                ++draft->reused;
                ++position;
                draft->hidden = std::move(draft->pending_hidden);
                std::array<float, 4> inject{};
                return gpu.apply(output, head.mix(draft->hidden, inject));
            }
            discard_proposal();
        }
        if (tokens.size() > 1) return prompt(tokens, cancelled);
        if (draft && !draft->hidden.empty() && position + 1 < context) {
            const auto proposal = qwen4_greedy(draft_step(tokens.front(), position - 1, true));
            const std::array<int32_t, 2> pair{tokens.front(), proposal};
            return prompt<true>(pair, cancelled);
        }
        if (draft && !draft->hidden.empty()) draft_step(tokens.front(), position - 1, false);
        Values x(8192);
        std::array<float, 4> inject{};
        load_token(tokens.front(), x, position);
        for (size_t i = 0; i < layers.size(); ++i) {
            if (i == 1) embedding(tokens.front(), x, position);
            auto& layer = layers[i];
            auto mixed = layer.attention.mix(x, inject);
            if (auto* g = std::get_if<Gdn>(&layer.block))
                combine(x, g->step(gpu, mixed), inject);
            else
                combine(x, std::get<Qsa>(layer.block).step(gpu, mixed, position, picture.rotary(position)), inject);
            mixed = layer.ffn.mix(x, inject);
            Token result;
            MatchedMoe::Batch* batch = nullptr;
#ifdef ANDESITE_HOT_EXPERTS
            batch = residency.get(i);
#endif
            layer.experts.forward(mixed, result, false, nullptr, batch);
            combine(x, result, inject);
        }
        ++position;
        if (draft && picture.rows.empty()) draft->hidden = x;
        return gpu.apply(output, head.mix(x, inject));
    }

    void verify_batched_reference() {
        // Haswell llama.cpp with the ordinary expert dot kernels. The IDs
        // exercise repeated expert routes within two consecutive 12-row chunks.
        constexpr std::array<int32_t, 24> ids{
            5237, 28336, 369, 498, 34, 41, 9251, 80, 16451, 19, 41332, 611,
            20668, 2, 329, 2195, 14322, 57171, 19934, 9485, 1723, 73, 19441, 16865};
        for (int pass = 0; pass < 2; ++pass) {
            reset();
            uint64_t hash = 14695981039346656037ull;
            for (size_t offset = 0; offset < ids.size(); offset += prompt_chunk) {
                const auto logits = forward(std::span(ids).subspan(offset, prompt_chunk));
                for (float v : logits)
                    hash = (hash ^ std::bit_cast<uint32_t>(v)) * 1099511628211ull;
            }
            if (hash != 0xcb2ce2de5c3894efull)
                throw std::runtime_error("Qwen4 batched logits differ from the CPU reference");
        }
        std::puts("CPU reference matched across two 12-token batches and reset");
    }
};

inline void require_host() {
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") || !__builtin_cpu_supports("f16c"))
        throw std::runtime_error("Qwen4 Haswell parity requires AVX2, FMA and F16C");
}

inline void verify(uint64_t hash) {
    // CPU llama.cpp 761b4fd69, Haswell, FP32 KV. See docs/precision/qwen4-match.md.
    if (hash != 0x6bc67f0168b252aaull) throw std::runtime_error("Qwen4 logits differ from the M8 reference");
    std::puts("M8 reference matched across 32 steps and reset");
}
}  // namespace basalt::models::qwen4exp::matched
