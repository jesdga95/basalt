// Native AMD Qwen4 fixture. Measure synchronous worker round trips, including IPC.
// Engine::start uses the CUDA --serve protocol, so share the underlying pipes instead.
#include "basalt/platform/file.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/platform/system.hpp"

#include <array>
#include <chrono>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace {
namespace platform = basalt::platform;
using Clock = std::chrono::steady_clock;

class Worker {
    platform::PipedChild pipe;
    std::string pending;

public:
    explicit Worker(const std::vector<std::string>& args) {
        std::string error;
        const auto log = "basalt-bench-" + std::to_string(platform::process_id()) + ".log";
        std::cerr << "Worker stderr in " << log << '\n';
        if (!platform::spawn_piped(args, log, pipe, error)) throw std::runtime_error(error);
        platform::set_stop_child(pipe.child);
    }

    int stop() {
        if (pipe.in_fd < 0) return 0;
        platform::close_fd(pipe.in_fd);  // EOF asks the worker to shut down.
        pipe.in_fd = -1;
        int status = platform::child_wait(pipe.child, 10000);
        if (status < 0) {
            platform::child_terminate(pipe.child);
            status = platform::child_wait(pipe.child, -1);
        }
        platform::clear_stop_child();
        platform::child_close(pipe.child);
        platform::close_fd(pipe.out_fd);
        return status;
    }

    ~Worker() { stop(); }

    std::string line() {
        while (pending.size() < 4096) {
            const auto end = pending.find('\n');
            if (end != std::string::npos) {
                auto reply = pending.substr(0, end);
                pending.erase(0, end + 1);
                if (!reply.empty() && reply.back() == '\r') reply.pop_back();
                return reply;
            }
            char buf[512];
            if (!platform::pipe_wait_readable(pipe.out_fd, 180000))
                throw std::runtime_error("worker timed out");
            const auto n = platform::pipe_read(pipe.out_fd, buf, sizeof buf);
            if (n <= 0) throw std::runtime_error("worker closed output");
            pending.append(buf, size_t(n));
        }
        throw std::runtime_error("oversized worker reply");
    }

    std::string request(const std::string& command) {
        if (!platform::pipe_write_all(pipe.in_fd, command.data(), command.size()))
            throw std::runtime_error("worker closed input");
        return line();
    }

    void reset() {
        if (request("R\n") != "OK") throw std::runtime_error("worker reset failed");
    }

    int predict(const std::string& command) {
        const auto reply = request(command);
        std::istringstream input(reply);
        std::string tag, extra;
        int token, reused;
        if (!(input >> tag >> token >> reused) || tag != "T" || token < 0 || token >= 248320 ||
            reused != 0 || (input >> extra))
            throw std::runtime_error("expected uncached prediction, received " + reply);
        return token;
    }
};

std::string prompt(int length) {
    constexpr std::array ids{760, 6511, 314, 9338, 369};
    std::string command = "P";
    for (int i = 0; i < length; ++i) {
        command += ' ';
        command += std::to_string(ids[size_t(i) % ids.size()]);
    }
    return command + "\n";
}

double milliseconds(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

void benchmark(Worker& worker) {
    while (worker.line() != "READY") {}  // device banners may precede READY
    std::array<int, 32> reference{};
    const auto prefix = prompt(5);
    for (int pass : {1, 2}) {
        if (pass == 2) worker.reset();
        std::array<int, 32> ids{};
        const auto start = Clock::now();
        ids[0] = worker.predict(prefix);
        const auto first = Clock::now();
        for (size_t i = 1; i < ids.size(); ++i)
            ids[i] = worker.predict("N " + std::to_string(ids[i - 1]) + "\n");
        const auto end = Clock::now();
        const double prefill = milliseconds(start, first);
        const double decode = milliseconds(first, end);
        std::cout << "pass=" << pass << " prefill_tokens=5 prefill_ms=" << prefill
                  << " prefill_tps=" << 5000 / prefill << " decode_tokens=31 decode_ms=" << decode
                  << " decode_tps=" << 31000 / decode << " passes_per_second=" << 1000 / (prefill + decode)
                  << " ids=";
        for (int id : ids) std::cout << ' ' << id;
        std::cout << std::endl;
        if (pass == 1) reference = ids;
        else if (reference != ids) throw std::runtime_error("replay diverged after reset");
    }
    for (int length : {1, 5, 16}) {
        worker.reset();
        const auto command = prompt(length);
        const auto start = Clock::now();
        const int token = worker.predict(command);
        const double ms = milliseconds(start, Clock::now());
        std::cout << "prefill_tokens=" << length << " prefill_ms=" << ms
                  << " prefill_tps=" << 1000 * length / ms << " id=" << token << std::endl;
        if (length == 5 && token != reference.front()) throw std::runtime_error("prefill replay diverged");
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) {
        std::cerr << "usage: basalt-bench WORKER FIRSTSHARD [SHADER_DIR]\n";
        return 2;
    }
    platform::ignore_broken_pipe();
    platform::install_child_stop_signals();
    try {
        std::vector<std::string> args{argv[1], "--qwen4-worker"};
        if (argc == 4) args.emplace_back(argv[3]);
        args.emplace_back(argv[2]);
        Worker worker(args);
        benchmark(worker);
        if (worker.stop() != 0) throw std::runtime_error("worker shutdown failed");
    } catch (const std::exception& error) {
        std::cerr << "basalt-bench: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
