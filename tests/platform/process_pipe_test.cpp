// tests/platform/process_pipe_test.cpp - platform::spawn_piped, the pipe calls and capture_output, with this program as
// the child. CPU only, no model. `--echo` is the child's mode: it answers each line of its input with the same line
// upper-cased on its output, reports on its error stream, and ends with code 7 when its input ends.
#include "basalt/core/progress.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/platform/system.hpp"

#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("process_pipe %-54s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
    failures |= !ok;
}

constexpr int kNotStarted = 3;   // `--exec` ends with this when exec_replacing returns with ENOENT

int child_echo() {
    // the protocol is newline-framed bytes: no text-mode translation may touch it
    basalt::platform::set_stdio_binary();
    std::fprintf(stderr, "child ready\n");
    std::fflush(stderr);
    std::string line;
    while (std::getline(std::cin, line)) {
        for (char& c : line) c = (char) std::toupper((unsigned char) c);
        std::cout << line << "\n" << std::flush;
    }
    return 7;
}

std::string read_line(int fd) {
    std::string line;
    char c = 0;
    while (basalt::platform::pipe_read(fd, &c, 1) == 1 && c != '\n') line += c;
    return line;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 2 && std::strcmp(argv[1], "--exec") == 0) {
        const int rc = basalt::platform::exec_replacing(std::vector<std::string>(argv + 2, argv + argc));
        return rc == -1 && errno == ENOENT ? kNotStarted : 1;
    }
    if (argc > 2 && std::strcmp(argv[1], "--exit") == 0)
        basalt::platform::hard_exit((int) std::strtoul(argv[2], nullptr, 0));
    if (argc > 1 && std::strcmp(argv[1], "--echo") == 0) return child_echo();
    if (argc > 1 && std::strcmp(argv[1], "--both") == 0) {
        std::fputs("to stdout\n", stdout);
        std::fflush(stdout);
        std::fputs("to stderr\n", stderr);
        return 0;
    }
    if (argc > 2 && std::strcmp(argv[1], "--print-arg") == 0) {
        std::fputs(argv[2], stdout);
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "--crash-terminate") == 0) {
        basalt::platform::install_crash_handler();
        basalt::core::progress_at("decode", 17, 64);
        try {
            throw std::runtime_error("boom");
        } catch (...) {
            std::terminate();
        }
    }
    if (argc > 1 && std::strcmp(argv[1], "--crash-abort") == 0) {
        basalt::platform::install_crash_handler();
        basalt::core::progress_at("decode", 17, 64);
        std::abort();
    }
    if (argc > 1 && std::strcmp(argv[1], "--hard-exit") == 0) {
        std::atexit([] {
            std::fputs("atexit-ran\n", stderr);
            std::fflush(stderr);
        });
        static std::mutex held;
        std::mutex ready_mu;
        bool ready = false;
        std::thread sleeper([&] {
            std::lock_guard<std::mutex> lk(held);
            // A protocol writer stuck in a write to a full pipe holds this lock.
#if defined(_WIN32)
            _lock_file(stdout);
#else
            flockfile(stdout);
#endif
            {
                std::lock_guard<std::mutex> rk(ready_mu);
                ready = true;
            }
            for (;;) std::this_thread::sleep_for(std::chrono::seconds(60));
        });
        sleeper.detach();
        for (;;) {
            {
                std::lock_guard<std::mutex> rk(ready_mu);
                if (ready) break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        std::fputs("before-hard-exit\n", stderr);
        basalt::core::release_gpu_fn().store([](std::FILE* f) { std::fputs("released-waits\n", f); });
        basalt::core::end_engine(basalt::core::kStallExit);
    }
    if (argc > 1 && std::strcmp(argv[1], "--hard-exit-blocked-release") == 0) {
        basalt::core::release_gpu_fn().store([](std::FILE* f) {
            std::fputs("entered-release\n", f);
            std::fflush(f);
            for (;;) std::this_thread::sleep_for(std::chrono::seconds(60));
        });
        basalt::core::end_engine(basalt::core::kStallExit, 200);
    }
    if (argc > 1 && std::strcmp(argv[1], "--hard-exit-blocked-last-look") == 0) {
        basalt::core::last_look_fn().store([](const char*) {
            for (;;) std::this_thread::sleep_for(std::chrono::seconds(60));
        });
        basalt::platform::arm_hard_exit_deadline(1, 200);
        // Second call after arming must be a no-op and keep exit code 1.
        basalt::platform::arm_hard_exit_deadline(99, 50);
        basalt::core::end_engine(1, 50);
    }
    if (argc > 1 && std::strcmp(argv[1], "--hard-exit-blocked-stderr") == 0) {
        std::mutex ready_mu;
        bool ready = false;
        std::thread locker([&] {
#if defined(_WIN32)
            _lock_file(stderr);
#else
            flockfile(stderr);
#endif
            {
                std::lock_guard<std::mutex> rk(ready_mu);
                ready = true;
            }
            for (;;) std::this_thread::sleep_for(std::chrono::seconds(60));
        });
        locker.detach();
        for (;;) {
            {
                std::lock_guard<std::mutex> rk(ready_mu);
                if (ready) break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        basalt::platform::arm_hard_exit_deadline(basalt::core::kStallExit, 200);
        basalt::log::error("basalt serve", "diagnostic blocked by held stderr lock");
        basalt::core::end_engine(basalt::core::kStallExit);
    }
    using namespace basalt::platform;
    const std::string self = module_path();
    check(!self.empty(), "the program knows its own path");
    check(process_id() > 0, "process_id");
    check(!python_interpreter(".").empty(), "python_interpreter names something");

    const std::string log = temp_dir() + "/basalt_process_pipe_test.err";
    PipedChild pc;
    std::string err;
    check(spawn_piped({self, "--echo"}, log, pc, err), "the child starts: " + err);
    if (pc.in_fd >= 0) {
        check(pc.child.id > 0 && pc.out_fd >= 0, "the child has an id and both pipes");
        check(pipe_write_all(pc.in_fd, "hello\n", 6), "a request is written");
        check(read_line(pc.out_fd) == "HELLO", "its reply comes back, no CR");
        std::string big(200000, 'x');
        big += "\n";
        check(pipe_write_all(pc.in_fd, big.data(), big.size()), "a request larger than a pipe buffer is written");
        std::string got = read_line(pc.out_fd);
        check(got.size() == 200000 && got[0] == 'X', "and answered in full");
        // pipe_wait_readable(-1) must wait until data arrives rather than returning false immediately.
        check(!pipe_wait_readable(pc.out_fd, 0), "quiet pipe is not immediately readable");
        std::thread delayed([in_fd = pc.in_fd] {
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
            (void) pipe_write_all(in_fd, "ping\n", 5);
        });
        check(pipe_wait_readable(pc.out_fd, -1), "pipe_wait_readable(-1) waits until data arrives");
        delayed.join();
        check(read_line(pc.out_fd) == "PING", "delayed reply read after infinite wait");
        check(child_wait(pc.child, 0) == -1, "the child is still running while its input is open");
        close_fd(pc.in_fd);
        pc.in_fd = -1;
        char c;
        check(pipe_read(pc.out_fd, &c, 1) == 0, "the end of its output is seen once it ends");
        check(child_wait(pc.child, 10000) == 7, "its exit code is reported");
        close_fd(pc.out_fd);
        child_close(pc.child);
        std::ifstream f(log);
        std::string line;
        std::getline(f, line);
        check(line.rfind("child ready", 0) == 0, "its error stream went to the log file");
    }
    std::remove(log.c_str());

    // a program that cannot be started is refused, not crashed
    PipedChild none;
    std::string err2;
    const bool started = spawn_piped({temp_dir() + "/basalt_no_such_program"}, log, none, err2);
    if (started) {   // fork starts a child that fails at exec: its exit code says so
        check(child_wait(none.child, 10000) != 0, "a missing program ends non-zero");
        close_fd(none.in_fd);
        close_fd(none.out_fd);
        child_close(none.child);
    } else {
        check(!err2.empty(), "a missing program is refused with a reason");
    }
    std::remove(log.c_str());

    // invalid descriptors never crash the CRT and fail cleanly
    char dummy = 0;
    check(pipe_wait_readable(-1, 0), "pipe_wait_readable(-1) counts as ready without crashing");
    check(!pipe_write_all(-1, "x", 1), "pipe_write_all(-1) fails cleanly");
    check(pipe_read(-1, &dummy, 1) == -1, "pipe_read(-1) fails cleanly");

    // an unopenable stderr_path fails cleanly instead of corrupting stdout
    {
        PipedChild bad_log;
        std::string bad_err;
        check(!spawn_piped({self, "--echo"}, temp_dir() + "/basalt_no_such_dir_xyz/err.log", bad_log, bad_err) && !bad_err.empty(),
              "unopenable stderr_path fails spawn_piped cleanly");
    }

    const auto both = capture_output({self, "--both"}, true);
    check(both && both->find("to stdout") != std::string::npos && both->find("to stderr") != std::string::npos,
          "capture_output with stderr mixed in");
    const auto only = capture_output({self, "--both"}, false);
    check(only && only->find("to stdout") != std::string::npos && only->find("to stderr") == std::string::npos,
          "capture_output without stderr");
    const std::string tricky = "a&echo INJECTED|b>c^d%TEMP%\"q\"";
    const auto lit = capture_output({self, "--print-arg", tricky}, false);
    check(lit.has_value() && *lit == tricky, "capture_output passes shell metacharacters literally");
    const auto missing = capture_output({temp_dir() + "/basalt_no_such_program_xyz"}, false);
    check(!missing.has_value(), "capture_output returns nullopt for missing program");

    // The launcher ends as the child does, also for a code that is negative as an int: a crash on Windows, or -1 itself.
    for (const char* code : {"7", "0xC0000005", "0xFFFFFFFF"})
        check(spawn_and_wait({self, "--exec", self, "--exit", code}) == spawn_and_wait({self, "--exit", code}),
              std::string("exec_replacing ends with the child's code ") + code);
    check(spawn_and_wait({self, "--exec", temp_dir() + "/basalt_no_such_program"}) == kNotStarted,
          "exec_replacing returns for a missing program");

    const std::string crash_log = temp_dir() + "/basalt_process_crash_test.err";
    PipedChild crashed;
    std::string crash_err;
    check(spawn_piped({self, "--crash-terminate"}, crash_log, crashed, crash_err), "crash child starts: " + crash_err);
    if (crashed.in_fd >= 0) {
        const int rc = child_wait(crashed.child, 10000);
        check(rc != 0, "crash child exits non-zero");
        close_fd(crashed.in_fd);
        close_fd(crashed.out_fd);
        child_close(crashed.child);
        std::ifstream cf(crash_log);
        std::string cline;
        std::getline(cf, cline);
        check(cline.find("basalt crash: error: unhandled exception (boom) in decode (17) chunk 64") != std::string::npos,
              "crash handler writes exception and stage to stderr");
    }
    std::remove(crash_log.c_str());

    const std::string abort_log = temp_dir() + "/basalt_process_abort_test.err";
    PipedChild aborted;
    std::string abort_err;
    check(spawn_piped({self, "--crash-abort"}, abort_log, aborted, abort_err), "abort child starts: " + abort_err);
    if (aborted.in_fd >= 0) {
        const int rc = child_wait(aborted.child, 10000);
        check(rc != 0, "abort child exits non-zero");
        close_fd(aborted.in_fd);
        close_fd(aborted.out_fd);
        child_close(aborted.child);
        std::ifstream af(abort_log);
        std::string aline;
        std::getline(af, aline);
        check(aline.find("basalt crash: error: SIGABRT in decode (17) chunk 64") != std::string::npos,
              "crash handler logs SIGABRT and stage to stderr");
    }
    std::remove(abort_log.c_str());

    const std::string hard_log = temp_dir() + "/basalt_process_hard_exit_test.err";
    PipedChild hard;
    std::string hard_err;
    check(spawn_piped({self, "--hard-exit"}, hard_log, hard, hard_err), "hard-exit child starts: " + hard_err);
    if (hard.in_fd >= 0) {
        const int rc = child_wait(hard.child, 10000);
        if (rc == -1) {
            child_terminate(hard.child);
            child_wait(hard.child, -1);
        }
        check(rc == basalt::core::kStallExit, "end_engine hard-exits promptly with kStallExit (70)");
        close_fd(hard.in_fd);
        close_fd(hard.out_fd);
        child_close(hard.child);
        std::ifstream hf(hard_log);
        std::string all((std::istreambuf_iterator<char>(hf)), std::istreambuf_iterator<char>());
        check(all.find("before-hard-exit") != std::string::npos, "end_engine flushes stderr before terminating");
        check(all.find("released-waits") != std::string::npos, "stall exit releases GPU waits with stdout locked");
        check(all.find("atexit-ran") == std::string::npos, "end_engine bypasses atexit and DLL teardown");
    }
    std::remove(hard_log.c_str());
    {
        const std::string blk_log = temp_dir() + "/basalt_process_pipe_blocked_release.err";
        PipedChild blk;
        std::string blk_err;
        check(spawn_piped({self, "--hard-exit-blocked-release"}, blk_log, blk, blk_err),
              "blocked-release child starts: " + blk_err);
        if (blk.in_fd >= 0) {
            const int rc = child_wait(blk.child, 5000);
            if (rc == -1) {
                child_terminate(blk.child);
                child_wait(blk.child, -1);
            }
            check(rc == basalt::core::kStallExit,
                  "end_engine deadline exits with kStallExit (70) even when release_gpu_fn blocks");
            close_fd(blk.in_fd);
            close_fd(blk.out_fd);
            child_close(blk.child);
            std::ifstream bf(blk_log);
            std::string all((std::istreambuf_iterator<char>(bf)), std::istreambuf_iterator<char>());
            check(all.find("entered-release") != std::string::npos,
                  "release_gpu_fn still runs before the hard-exit deadline fires");
        }
        std::remove(blk_log.c_str());
    }
    {
        const std::string ll_log = temp_dir() + "/basalt_process_pipe_blocked_last_look.err";
        PipedChild ll;
        std::string ll_err;
        check(spawn_piped({self, "--hard-exit-blocked-last-look"}, ll_log, ll, ll_err),
              "blocked-last-look child starts: " + ll_err);
        if (ll.in_fd >= 0) {
            const int rc = child_wait(ll.child, 5000);
            if (rc == -1) {
                child_terminate(ll.child);
                child_wait(ll.child, -1);
            }
            check(rc == 1,
                  "hard-exit deadline fires on blocked last_look_fn and keeps first armed exit code");
            close_fd(ll.in_fd);
            close_fd(ll.out_fd);
            child_close(ll.child);
        }
        std::remove(ll_log.c_str());
    }
    {
        const std::string se_log = temp_dir() + "/basalt_process_pipe_blocked_stderr.err";
        PipedChild se;
        std::string se_err;
        check(spawn_piped({self, "--hard-exit-blocked-stderr"}, se_log, se, se_err),
              "blocked-stderr child starts: " + se_err);
        if (se.in_fd >= 0) {
            const int rc = child_wait(se.child, 5000);
            if (rc == -1) {
                child_terminate(se.child);
                child_wait(se.child, -1);
            }
            check(rc == basalt::core::kStallExit,
                  "hard-exit deadline fires with kStallExit (70) even when stderr is locked");
            close_fd(se.in_fd);
            close_fd(se.out_fd);
            child_close(se.child);
        }
        std::remove(se_log.c_str());
    }
    return failures ? 1 : 0;
}
