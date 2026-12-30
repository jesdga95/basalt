#pragma once

#include "basalt/platform/process.hpp"
#include "matched_session.hpp"

#include <charconv>
#include <string_view>

namespace basalt::models::qwen4exp::matched {

// The caller sends one command at a time. R can also interrupt a pending forward.
// Keep lookahead in the same buffer as the blocking reads to catch coalesced writes.
class Commands {
    std::string pending;
    bool eof = false;

    bool read() {
        char chunk[4096];
        const auto n = platform::pipe_read(0, chunk, sizeof(chunk));
        if (n < 0) throw std::runtime_error("worker input failed");
        if (n == 0) eof = true;
        else pending.append(chunk, size_t(n));
        return !eof;
    }

public:
    bool cancelled() {
        while (!eof && (pending.empty() || pending == "R") && platform::pipe_wait_readable(0, 0)) read();
        return pending.starts_with("R\n");
    }

    bool next(std::string& line) {
        constexpr size_t limit = 2 + 7 * max_context;
        bool oversized = false;
        for (;;) {
            const size_t end = pending.find('\n');
            if (end != std::string::npos) {
                line = oversized || end > limit ? "" : pending.substr(0, end);
                pending.erase(0, end + 1);
                return true;
            }
            if (pending.size() > limit) {
                oversized = true;
                pending.clear();
            }
            if (eof || !read()) return false;
        }
    }
};

inline std::vector<int32_t> parse_tokens(std::string_view line) {
    std::vector<int32_t> ids;
    while (!line.empty()) {
        if (line.front() != ' ') throw std::invalid_argument("missing token separator");
        line.remove_prefix(1);
        int32_t id;
        const auto [end, error] = std::from_chars(line.data(), line.data() + line.size(), id);
        if (error != std::errc{} || id < 0 || uint32_t(id) >= GgufSessionConfig::vocab)
            throw std::invalid_argument("invalid token");
        if (ids.size() == max_context) throw std::out_of_range("prompt exceeds context");
        ids.push_back(id);
        line.remove_prefix(size_t(end - line.data()));
    }
    if (ids.empty()) throw std::invalid_argument("missing tokens");
    return ids;
}

template<class Model>
void serve_tokens(Model& session) {
    Commands input;
    std::vector<int32_t> cached;
    int32_t prediction = -1;
    auto reset = [&] {
        cached.clear();
        session.reset();
    };
    std::puts("READY");
    std::fflush(stdout);
    std::string line;
    while (input.next(line)) {
        try {
            if (line.starts_with("I\t")) {
                const auto a = line.find('\t', 2);
                const auto b = line.rfind('\t');
                if (a >= b) throw std::invalid_argument("missing image encode fields");
                const auto start = std::chrono::steady_clock::now();
                auto image = Picture::project(line.substr(2, a - 2), line.substr(a + 1, b - a - 1),
                                              session.context, session.image_encoder());
                image.write(line.substr(b + 1));
                const double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - start).count();
                std::printf("OK %zu %d %d %.2f fit=%dx%d\n", image.count(), image.nx, image.ny,
                            ms, image.nx * 32, image.ny * 32);
            } else if (line == "R") {
                reset();
                std::puts("OK");
            } else {
                const bool raw_image = line.starts_with("V\t");
                const bool image = raw_image || line.starts_with("B\t");
                if (!image && (line.empty() || (line.front() != 'P' && line.front() != 'N')))
                    throw std::invalid_argument("invalid command");
                std::vector<int32_t> ids;
                if (image) {
                    reset();
                    const auto a = line.find('\t', 2);
                    const auto b = line.rfind('\t');
                    if (b <= 1 || (raw_image ? a >= b : a != b))
                        throw std::invalid_argument("missing image fields");
                    ids = parse_tokens(std::string_view(line).substr(b + 1));
                    if (raw_image)
                        session.picture.prepare(line.substr(2, a - 2), line.substr(a + 1, b - a - 1),
                                                ids, session.context, session.image_encoder());
                    else
                        session.picture.load(line.substr(2, b - 2), ids, session.context);
                } else {
                    if (line.front() == 'P' && !session.picture.rows.empty()) reset();
                    ids = parse_tokens(std::string_view(line).substr(1));
                }
                size_t reused = 0;
                if (line.front() == 'N') {
                    if (ids.size() != 1 || cached.empty()) throw std::invalid_argument("invalid continuation");
                    if (cached.size() == session.context) throw std::out_of_range("context full");
                } else if (ids.size() >= cached.size() && std::equal(cached.begin(), cached.end(), ids.begin())) {
                    reused = cached.size();
                } else {
                    // Recurrent state cannot be truncated to a shorter common prefix.
                    reset();
                }
                const auto suffix = std::span<const int32_t>(ids).subspan(reused);
                if (!suffix.empty()) {
                    auto logits = session.forward(suffix, [&] { return input.cancelled(); });
                    if (input.cancelled()) continue;  // R remains queued and sends the only reply.
                    prediction = qwen4_greedy(logits);
                    cached.insert(cached.end(), suffix.begin(), suffix.end());
                }
                std::printf("T %d %zu\n", prediction, reused);
            }
        } catch (const std::exception& error) {
            if (!line.starts_with("I\t")) reset();
            std::string message(error.what());
            message.resize(std::min(message.size(), message.find_first_of("\r\n")));
            std::printf("E %s\n", message.c_str());
        }
        std::fflush(stdout);
    }
}

template<class Device, class ArenaFactory>
void run_worker(const char* path, const typename Device::Context& device, const std::string& directory,
                uint64_t available, ArenaFactory make_arena, const char* requested, const char* option) {
    unsigned context = GgufSessionConfig::context;
    if (requested && std::string_view(requested) == "--draft" && !option) {
        option = requested;
        requested = nullptr;
    }
    if (option && std::string_view(option) != "--draft")
        throw std::invalid_argument("invalid worker option");
    if (requested) {
        const auto end = requested + std::strlen(requested);
        const auto [ptr, error] = std::from_chars(requested, end, context);
        if (error != std::errc{} || ptr != end || context < GgufSessionConfig::context ||
            context > max_context || context % 256)
            throw std::invalid_argument("context must be a multiple of 256 from 2048 through 8192");
    }
    require_host();
    if (available < qwen4_arena_bytes) throw std::runtime_error("insufficient device budget");
    const auto model = GgufModel::open(path);
    GgufSessionConfig::validate(model);
    auto arena = make_arena(qwen4_arena_bytes);
    Session<Device> session(device, arena, model, directory, context, option != nullptr);
    serve_tokens(session);
    session.report_drafting();
}

}  // namespace basalt::models::qwen4exp::matched
