// tests/models/qwen4exp/load/ple_lock_test.cpp - how much of the n-gram table --ple-lock-mib holds
#include "basalt/models/qwen4exp/kernels/ngram.hpp"

#include <cstdint>
#include <cstdio>

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

int main() {
    using basalt::kernels::ple_lock_bytes;
    constexpr uint64_t GiB = 1ull << 30;
    constexpr uint64_t table = 54400261120ull;   // an EXL3 2.66 bpw table, as the pack reports it
    check(ple_lock_bytes(0, table) == 0, "0 holds nothing");
    check(ple_lock_bytes(UINT64_MAX, table) == table, "UINT64_MAX holds the whole table");
    check(ple_lock_bytes(table, table) == table, "exactly the table holds it whole");
    check(ple_lock_bytes(table + 1, table) == table, "more than the table holds it whole");
    check(ple_lock_bytes(1ull << 20, table) == (1ull << 20), "1 MiB is a page multiple");
    check(ple_lock_bytes((1ull << 20) + 1, table) == (1ull << 20), "1 MiB + 1 rounds down to 1 MiB");
    check(ple_lock_bytes(4095, table) == 0, "below one page holds nothing");
    check(ple_lock_bytes(4096, table) == 4096, "one page holds one page");
    check(ple_lock_bytes(10 * GiB, table) == 10 * GiB, "10 GiB of a 50 GiB table");
    check(ple_lock_bytes(UINT64_MAX - 1, table) == table, "UINT64_MAX - 1 also holds it whole");
    std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
