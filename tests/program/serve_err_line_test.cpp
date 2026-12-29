// tests/program/serve_err_line_test.cpp - emit_err writes the protocol ERR line to stdout and
// the same text to engine.log.
#include "busy_scope.hpp"
#include "err_line.hpp"

#include "basalt/platform/clock.hpp"

#include <cstdio>
#include <filesystem>
#include <string>

namespace {

int failures = 0;

std::string read_all(std::FILE* f) {
    std::fflush(f);
    std::fseek(f, 0, SEEK_SET);
    std::string out;
    char buf[512];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) out.append(buf, n);
    return out;
}

bool check_emit(const std::filesystem::path& out_path,
                const std::filesystem::path& err_path,
                const std::string& want_text,
                const auto& call) {
    const std::string out_s = out_path.string();
    const std::string err_s = err_path.string();
    if (std::freopen(out_s.c_str(), "w+b", stdout) == nullptr) {
        ++failures;
        return false;
    }
    if (std::freopen(err_s.c_str(), "w+b", stderr) == nullptr) {
        std::fclose(stdout);
        ++failures;
        return false;
    }
    call();
    if (read_all(stdout) != "ERR " + want_text + "\n") ++failures;
    if (read_all(stderr) != "basalt serve: error: " + want_text + "\n") ++failures;
    return true;
}

}  // namespace

int main() {
    const auto stamp = std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const auto dir = std::filesystem::temp_directory_path();
    const auto out_path = dir / ("serve_err_line_test_" + stamp + "_out.txt");
    const auto err_path = dir / ("serve_err_line_test_" + stamp + "_err.txt");

    const std::string long_text(1200, 'y');
    const bool open =
        check_emit(out_path, err_path, "failure 7 x",
                   [] { basalt::program::serve::emit_err("failure %d %s", 7, "x"); }) &&
        check_emit(out_path, err_path, "100% done",
                   [] { basalt::program::serve::emit_err("100%% done"); }) &&
        check_emit(out_path, err_path, "engine_exit: read at 50% failed",
                   [] { basalt::program::serve::emit_engine_exit("read at 50% failed"); }) &&
        check_emit(out_path, err_path, long_text,
                   [&] { basalt::program::serve::emit_err("%s", long_text.c_str()); });

    if (open) {
        std::fclose(stdout);
        std::fclose(stderr);
    }
    std::error_code ec;
    std::filesystem::remove(out_path, ec);
    std::filesystem::remove(err_path, ec);

    // BusyScope arms the stall watchdog over encode commands and restores idle on exit.
    {
        auto& p = basalt::core::progress();
        const uint64_t beats_before = p.beats.load();
        const bool busy_before = p.busy.load();
        {
            const basalt::program::serve::BusyScope scope("encode");
            if (!p.busy.load()) ++failures;
            if (std::string(p.where.load()) != "encode") ++failures;
            if (p.beats.load() <= beats_before) ++failures;
            const uint64_t mid = p.beats.load();
            basalt::core::progress_beat();
            if (p.beats.load() != mid + 1) ++failures;
        }
        if (p.busy.load() != busy_before) ++failures;
        if (!busy_before && std::string(p.where.load()) != "idle") ++failures;
    }

    return failures == 0 ? 0 : 1;
}
