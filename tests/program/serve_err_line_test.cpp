// tests/program/serve_err_line_test.cpp - emit_err writes the protocol ERR line to stdout and
// the same text to engine.log.
#include "err_line.hpp"

#include <cstdio>
#include <string>

#ifdef _WIN32
#include <io.h>
#define BASALT_DUP _dup
#define BASALT_DUP2 _dup2
#define BASALT_FILENO _fileno
#define BASALT_CLOSE _close
#else
#include <unistd.h>
#define BASALT_DUP dup
#define BASALT_DUP2 dup2
#define BASALT_FILENO fileno
#define BASALT_CLOSE close
#endif

namespace {

int failures = 0;

void check(const std::string& got, const std::string& want, const std::string& what) {
    const bool ok = got == want;
    std::printf("serve err line %-38s %s\n", what.c_str(), ok ? "ok" : "FAILED");
    if (!ok) {
        std::printf("   got  [%s]\n   want [%s]\n", got.c_str(), want.c_str());
        ++failures;
    }
}

std::string read_all(std::FILE* f) {
    std::fflush(f);
    std::fseek(f, 0, SEEK_SET);
    std::string out;
    char buf[512];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) out.append(buf, n);
    return out;
}

void check_emit(const std::string& want_text, const std::string& name,
                const auto& call) {
    std::FILE* out = std::tmpfile();
    std::FILE* err = std::tmpfile();
    if (out == nullptr || err == nullptr) {
        if (out) std::fclose(out);
        if (err) std::fclose(err);
        std::printf("serve err line %-38s FAILED (tmpfile)\n", name.c_str());
        ++failures;
        return;
    }
    std::fflush(stdout);
    std::fflush(stderr);
    const int saved_out = BASALT_DUP(BASALT_FILENO(stdout));
    const int saved_err = BASALT_DUP(BASALT_FILENO(stderr));
    BASALT_DUP2(BASALT_FILENO(out), BASALT_FILENO(stdout));
    BASALT_DUP2(BASALT_FILENO(err), BASALT_FILENO(stderr));
    call();
    std::fflush(stdout);
    std::fflush(stderr);
    BASALT_DUP2(saved_out, BASALT_FILENO(stdout));
    BASALT_DUP2(saved_err, BASALT_FILENO(stderr));
    BASALT_CLOSE(saved_out);
    BASALT_CLOSE(saved_err);
    check(read_all(out), "ERR " + want_text + "\n", name + " stdout");
    check(read_all(err), "basalt serve: error: " + want_text + "\n", name + " stderr");
    std::fclose(out);
    std::fclose(err);
}

}  // namespace

int main() {
    check_emit("failure 7 x", "protocol and log text",
               [] { basalt::program::serve::emit_err("failure %d %s", 7, "x"); });
    check_emit("100% done", "format percent signs",
               [] { basalt::program::serve::emit_err("100%% done"); });
    const std::string long_text(1200, 'y');
    check_emit(long_text, "message longer than first buffer",
               [&] { basalt::program::serve::emit_err("%s", long_text.c_str()); });
    return failures == 0 ? 0 : 1;
}
