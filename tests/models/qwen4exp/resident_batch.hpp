#pragma once

#include "matched_attention.hpp"
#include "moe_replay.hpp"

namespace basalt::models::qwen4exp::matched {

// One contiguous allocation per populated layer. Input words 0..15 are
// weight offsets, 16..17 are formats. At 32 begin either eight Q8_K blocks
// shared by gate/up or two blocks per down input. The IQ3_S grid starts
// at word 1200. Keep this layout in sync with both RESIDENT kernels.
template<class Device>
class ResidentBatch final : public MatchedMoe::Batch {
    using Expert = MatchedMoe::Expert;
    using Matrix = MatchedMoe::Matrix;
    using Arena = typename Device::Arena;
    using Slice = typename Arena::Slice;
    static constexpr size_t grid = 32 + 16 * 73;
    static constexpr size_t input_bytes = grid * 4 + sizeof(iq3s_grid);
    static_assert(sizeof(block_q8_K) == 73 * 4);
    Device& device;
    const Expert& expert;
    Arena arena;
    Slice input, output, weights;
    std::array<std::array<uint32_t, 3>, 256> offsets{};
    static size_t bytes(const Matrix& m) { return m.rows * m.stride; }

public:
    size_t calls = 0;

    static bool supported(const Expert& e) {
        for (auto m : {&e.gate, &e.up, &e.down})
            if (m->type != GGML_TYPE_IQ3_S && m->type != GGML_TYPE_IQ4_XS && m->type != GGML_TYPE_Q4_K)
                return false;
        return true;
    }

    static size_t capacity(const Expert& e, size_t n) {
        return (bytes(e.gate) + bytes(e.up) + bytes(e.down)) * n + 131072;
    }

    ResidentBatch(Device& d, const Expert& e, std::span<const unsigned> ids, std::stop_token stop)
        : device(d), expert(e), arena(d.make(capacity(e, ids.size()))),
          input(arena.allocate(input_bytes)), output(arena.allocate(8 * 2048 * sizeof(float))),
          weights(arena.allocate(capacity(e, ids.size()) - 131072)) {
        size_t cursor = 0;
        for (auto id : ids) {
            if (stop.stop_requested()) break;
            unsigned op = 0;
            for (auto m : {&e.gate, &e.up, &e.down}) {
                offsets[id][op++] = uint32_t(cursor / 4);
                d.copy(arena, weights, cursor, m->data + id * bytes(*m), bytes(*m));
                cursor += bytes(*m);
            }
        }
        d.finish();
    }

    // Up always follows a nonempty gate, so its offset is never zero.
    bool has(unsigned id) const override { return offsets[id][1] != 0; }

    unsigned limit() const override { return Device::dispatch_limit; }

    void run(const MatchedMoe::Route& route, std::span<const unsigned> indices,
             const float* x, MatchedMoe::Rows& results) override {
        alignas(64) uint32_t data[input_bytes / 4]{};
        alignas(64) float y[8 * 2048];
        const unsigned n = unsigned(indices.size());
        for (unsigned j = 0; j < n; ++j) {
            const auto id = route.ids[indices[j]];
            data[2 * j] = offsets[id][0];
            data[2 * j + 1] = offsets[id][1];
        }
        calls += n;
        const auto pack = ggml_get_type_traits_cpu_avx2(GGML_TYPE_Q8_K)->from_float;
        std::memcpy(data + grid, iq3s_grid, sizeof(iq3s_grid));
        data[16] = expert.gate.type;
        data[17] = expert.up.type;
        pack(x, data + 32, 2048);
        device.dot(arena, input, weights, output, {2048, n * 1024, 0}, data, y);
        for (unsigned j = 0; j < n; ++j) {
            data[j] = offsets[route.ids[indices[j]]][2];
            float* gate = y + j * 1024;
            expert_swiglu(gate, gate + 512);
            pack(gate, data + 32 + j * 146, 512);
        }
        data[16] = expert.down.type;
        device.dot(arena, input, weights, output, {512, n * 2048, 0}, data, y);
        for (unsigned j = 0; j < n; ++j)
            std::copy_n(y + j * 2048, 2048, results[indices[j]].data());
    }
};

}  // namespace basalt::models::qwen4exp::matched
