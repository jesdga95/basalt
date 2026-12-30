#pragma once

#include "models/qwen4exp/gguf_session.hpp"
#include "models/qwen4exp/gguf_tokenizer.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <filesystem>

inline constexpr uint64_t qwen4_arena_bytes = 2560ull << 20;

inline int32_t qwen4_greedy(const std::vector<float>& y) {
    if (y.size() != basalt::models::qwen4exp::GgufSessionConfig::vocab)
        throw std::runtime_error("incomplete Qwen4 logit row");
    if (!std::all_of(y.begin(), y.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("nonfinite logit");
    return int32_t(std::max_element(y.begin(), y.end()) - y.begin());
}

template<class ArenaFactory, class SessionFactory, class Budget>
uint64_t run_greedy(const char* path, const char* output, ArenaFactory make_arena, SessionFactory make_session,
                    Budget budget) {
    if (std::filesystem::exists(output)) throw std::runtime_error("logits output already exists");
    const auto model = basalt::GgufModel::open(path);
    basalt::models::qwen4exp::GgufSessionConfig::validate(model);
    basalt::program::Tokenizer tokenizer;
    basalt::models::qwen4exp::load_gguf_tokenizer(model.meta(), tokenizer);
    std::vector<int32_t> prompt;
    std::string error;
    if (!tokenizer.encode("The capital of France is", false, {}, {}, prompt, error) ||
        prompt != std::vector<int32_t>{760, 6511, 314, 9338, 369})
        throw std::runtime_error("unexpected Qwen4 prompt");
    constexpr uint64_t bytes = qwen4_arena_bytes;
    const auto [available, baseline] = budget();
    if (available < bytes) throw std::runtime_error("insufficient device budget");
    auto arena = make_arena(bytes);
    auto session = make_session(arena, model);
    uint64_t peak = budget().second;
    std::printf("arena used %llu of %llu bytes, initial usage %llu available %llu\n",
                (unsigned long long) arena.used(), (unsigned long long) bytes,
                (unsigned long long) baseline, (unsigned long long) available);
    std::ofstream file(output, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open logits output");
    std::vector<std::vector<float>> first;
    for (int pass = 0; pass < 2; ++pass) {
        if (pass) session.reset();
        auto ids = prompt;
        std::string text;
        for (int i = 0; i < 32; ++i) {
            auto y = session.forward(ids);
            peak = std::max(peak, budget().second);
            const int32_t id = qwen4_greedy(y);
            text += tokenizer.token_bytes(id);
            ids.assign(1, id);
            std::printf("pass %d step %d id %d logit %.8g\n", pass, i, id, y[id]);
            std::fflush(stdout);
            if (!pass) {
                file.write(reinterpret_cast<const char*>(y.data()), y.size() * sizeof(float));
                if (!file.flush()) throw std::runtime_error("logit output failed");
                first.push_back(std::move(y));
            } else if (std::memcmp(y.data(), first[i].data(), y.size() * sizeof(float))) {
                throw std::runtime_error("logits changed after reset");
            }
        }
        if constexpr (requires { session.resident_calls(); })
            std::printf("resident routed calls %zu\n", session.resident_calls());
        std::printf("completion %s\n", text.c_str());
    }
    std::printf("sampled peak device-local usage %llu bytes\n", (unsigned long long) peak);
    // Freeze the complete row sequence only after both free-running passes.
    uint64_t hash = 14695981039346656037ull;
    for (const auto& row : first)
        for (float v : row) hash = (hash ^ std::bit_cast<uint32_t>(v)) * 1099511628211ull;
    if constexpr (requires { session.verify_batched_reference(); })
        session.verify_batched_reference();
    return hash;
}
