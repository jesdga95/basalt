#pragma once

#include "matched_session.hpp"
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <fstream>
#include <numeric>

namespace basalt::models::qwen4exp::matched {

struct MoeShape {
    uint32_t width, rows, type;
};

struct Transfers {
    size_t host = 0, resident = 0, staged = 0, pinned_bytes = 0, staged_bytes = 0;
    size_t inputs = 0, outputs = 0, dispatches = 0;
    std::array<size_t, 3> formats{};
};

// The same nine slots are reused layer by layer. Slots 0..7 stay pinned for
// all six evaluations. Slot 8 is overwritten on every staged expert call.
template<class Arena, class Dispatch>
class ExpertPlacement final : public MatchedMoe::Placement {
    using Slice = typename Arena::Slice;
    using Matrix = MatchedMoe::Matrix;
    Arena& arena;
    Dispatch dispatch;
    Transfers& t;
    Slice input, output;
    std::vector<Slice> slots;
    std::vector<uint8_t> check;
    unsigned layer;

    void copy(const Matrix& m, size_t expert, Slice slot) {
        const auto bytes = m.rows * m.stride;
        const auto* src = m.data + expert * bytes;
        arena.upload(slot, src, bytes);
        check.resize(bytes);
        arena.download(slot, check.data(), bytes);
        if (std::memcmp(src, check.data(), bytes)) throw std::runtime_error("expert transfer mismatch");
        (expert < 8 ? t.pinned_bytes : t.staged_bytes) += bytes;
    }

public:
    ExpertPlacement(Arena& a, Dispatch d, Transfers& totals, uint64_t alignment)
        : arena(a), dispatch(d), t(totals),
          input(a.allocate(8 * sizeof(block_q8_K) + sizeof(iq3s_grid), alignment)),
          output(a.allocate(2048 * sizeof(float), alignment)), layer(0) {
        for (int i = 0; i < 27; ++i) slots.push_back(a.allocate(4096 * sizeof(block_q4_K), alignment));
    }

    void pin(const MatchedMoe::Expert& e, unsigned index) {
        layer = index;
        unsigned op = 0;
        for (auto* m : {&e.gate, &e.up, &e.down}) {
            if (m->type != GGML_TYPE_IQ3_S && m->type != GGML_TYPE_IQ4_XS && m->type != GGML_TYPE_Q4_K)
                throw std::runtime_error("unsupported routed expert type");
            for (unsigned i = 0; i < 8; ++i) copy(*m, i, slots[i * 3 + op]);
            ++op;
        }
    }

    bool on_device(size_t expert) override {
        if (expert < 8) ++t.resident;
        else if (expert < 16) ++t.staged;
        else ++t.host;
        return expert < 16;
    }

    void project(const Matrix& m, size_t expert, unsigned op, const float* x, float* out) override {
        const auto slot = slots.at(3 * std::min<size_t>(expert, 8) + op);
        if (expert >= 8) copy(m, expert, slot);
        alignas(64) block_q8_K activation[8];
        const auto bytes = ggml_row_size(GGML_TYPE_Q8_K, m.width);
        ggml_get_type_traits_cpu_avx2(GGML_TYPE_Q8_K)->from_float(x, activation, m.width);
        arena.upload(input, activation, bytes);
        t.inputs += bytes;
        if (m.type == GGML_TYPE_IQ3_S) {
            arena.upload(input, iq3s_grid, sizeof(iq3s_grid), bytes);
            t.inputs += sizeof(iq3s_grid);
        }
        const MoeShape shape{uint32_t(m.width), uint32_t(m.rows), uint32_t(m.type)};
        dispatch(input, slot, output, shape);
        arena.download(output, out, m.rows * sizeof(float));
        t.outputs += m.rows * sizeof(float);
        ++t.dispatches;
        ++t.formats[m.type == GGML_TYPE_IQ3_S ? 0 : m.type == GGML_TYPE_IQ4_XS ? 1 : 2];
        std::array<float, 2048> expected;
        m.project(expert, x, expected.data());
        for (size_t r = 0; r < m.rows; ++r) {
            if (std::memcmp(expected.data() + r, out + r, sizeof(float))) {
                std::printf("layer %u expert %zu op %u type %u row %zu host %a device %a\n",
                            layer, expert, op, shape.type, r, expected[r], out[r]);
                throw std::runtime_error("expert dot mismatch");
            }
        }
    }
};

inline std::vector<float> capture(const std::string& path, size_t count) {
    std::ifstream file(path, std::ios::binary);
    std::vector<float> data(count);
    if (!file.read(reinterpret_cast<char*>(data.data()), count * sizeof(float)) || file.peek() != EOF ||
        !std::all_of(data.begin(), data.end(), [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("invalid capture " + path);
    return data;
}

template<class Arena, class Dispatch>
void replay_moe(const char* path, const std::string& root, Arena& arena, uint64_t alignment, Dispatch dispatch) {
    require_host();
    const auto model = GgufModel::open(path);
    GgufSessionConfig::validate(model);
    Transfers t;
    ExpertPlacement placement(arena, dispatch, t, alignment);
    for (unsigned layer = 0; layer < 40; ++layer) {
        MatchedMoe moe(model, layer);
        placement.pin(moe.routed(), layer);
        for (unsigned step = 0; step < 6; ++step) {
            const unsigned rows = !step && layer != 39 ? 5 : 1;
            const auto index = 40 * step + layer;
            const auto suffix = "-" + std::to_string(layer) + ".bin";
            const auto input = capture(root + "/router6/mix-" + std::to_string(index * 3 + 1) +
                                       "-hc_mixed" + suffix, rows * 2048);
            auto load = [&](unsigned field, const char* name, unsigned width) {
                return capture(root + "/experts8/ffn/" + std::to_string(index * 12 + field) + "-" +
                               name + suffix, width * rows);
            };
            const auto logits = load(0, "ffn_moe_logits", 256);
            const auto weights = load(1, "ffn_moe_weights_norm", 8);
            const auto expected = load(11, "ffn_out", 2048);
            for (unsigned r = 0; r < rows; ++r) {
                std::array<int, 256> order;
                std::iota(order.begin(), order.end(), 0);
                std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                    return logits[256 * r + a] > logits[256 * r + b];
                });
                std::span<const float, 2048> x(input.data() + r * 2048, 2048);
                for (bool mixed : {false, true}) {
                    std::array<float, 2048> y;
                    auto route = moe.forward(x, y, rows > 1, mixed ? &placement : nullptr);
                    if (!std::equal(route.ids.begin(), route.ids.end(), order.begin()) ||
                        std::memcmp(route.weights.data(), weights.data() + r * 8, sizeof(route.weights)) ||
                        std::memcmp(y.data(), expected.data() + r * 2048, sizeof(y)))
                        throw std::runtime_error("MoE capture mismatch at layer " + std::to_string(layer) +
                                                 " step " + std::to_string(step) + " row " + std::to_string(r));
                }
            }
        }
    }
    std::printf("host %zu resident %zu staged %zu dispatches %zu IQ3_S %zu IQ4_XS %zu Q4_K %zu\n",
                t.host, t.resident, t.staged, t.dispatches, t.formats[0], t.formats[1], t.formats[2]);
    std::printf("bytes pinned %zu staged %zu inputs %zu outputs %zu arena %llu\n", t.pinned_bytes,
                t.staged_bytes, t.inputs, t.outputs, (unsigned long long) arena.used());
    // Freeze traffic for the original six evaluations, including the IQ3_S codebooks.
    if (t.host != 2974 || t.resident != 101 || t.staged != 93 || t.dispatches != 582 ||
        t.formats != std::array<size_t, 3>{266, 255, 61} || t.pinned_bytes != 486277120 ||
        t.staged_bytes != 145686528 || t.inputs != 1564432 || t.outputs != 2383872)
        throw std::runtime_error("placement or transfer counts changed");
    std::puts("Host and mixed placements matched 3168 ordered IDs and weights and 811008 FFN values");
}
}  // namespace basalt::models::qwen4exp::matched
