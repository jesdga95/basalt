// tests/common/suite_main.hpp - tiny runner for merged C++ test suites.
// Usage: <suite_bin> [--filter <substring>] [<exact_or_substring>]
#pragma once

#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <string>

namespace basalt::test {

struct SuiteEntry {
    const char* name;
    int (*fn)();
};

inline int run_suite(const char* suite_name, std::initializer_list<SuiteEntry> entries, int argc, char** argv) {
    const char* filter = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--filter") == 0 && i + 1 < argc) {
            filter = argv[++i];
        } else if (argv[i][0] != '-') {
            filter = argv[i];
        }
    }
    int ran = 0;
    int skipped = 0;
    for (const SuiteEntry& e : entries) {
        if (filter != nullptr && std::strstr(e.name, filter) == nullptr) continue;
        ++ran;
        const int rc = e.fn();
        if (rc == 77) {
            ++skipped;
            std::printf("[%s] %s: SKIP\n", suite_name, e.name);
        } else if (rc != 0) {
            std::fprintf(stderr, "[%s] %s: FAIL (rc=%d)\n", suite_name, e.name, rc);
            return rc;
        }
    }
    if (ran == 0) {
        std::fprintf(stderr, "[%s] no tests matched filter '%s'\n", suite_name, filter ? filter : "");
        return 1;
    }
    if (skipped == ran) return 77;
    std::printf("[%s] %d passed%s\n", suite_name, ran - skipped,
                skipped ? " (some skipped)" : "");
    return 0;
}

}  // namespace basalt::test
