// tests/models/qwen4exp/load/ple_io_test.cpp - --ple-io auto: when the n-gram table goes into RAM (host only)
#include "basalt/models/qwen4exp/options.hpp"
#include "models/qwen4exp/load/ple_io.hpp"

#include <cstdint>
#include <cstdio>

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

int main() {
    using basalt::models::qwen4exp::generate::ple_auto_ram;
    constexpr uint64_t GiB = 1ull << 30;
    const uint64_t table = 21760487424ull;   // 160003584 rows x 136 B
    const uint64_t reserve = 4 * GiB;

    check(basalt::models::qwen4exp::Options().ple_io == "auto", "Qwen4's default is auto");
    check(ple_auto_ram(true, true, 30 * GiB, reserve, table), "the RAM left holds the table and the reserve: RAM");
    check(!ple_auto_ram(true, true, 20 * GiB, reserve, table), "it does not: direct");
    check(ple_auto_ram(true, true, reserve + table, reserve, table), "exactly the table above the reserve: RAM");
    check(!ple_auto_ram(true, true, reserve + table - 1, reserve, table), "a byte short: direct");
    check(!ple_auto_ram(true, true, 2 * GiB, reserve, table), "less RAM than the reserve: direct");
    check(!ple_auto_ram(false, true, 60 * GiB, reserve, table), "experts left to the file keep the RAM for the OS cache: direct");
    // the reading that decides is taken after the start placed the experts and held the serving buffers: 42 GiB before
    // them, less a 16.91 GiB expert copy and a 3.95 GiB checkpoint pool, leaves 21.14 GiB, short of 20.27 + 4
    const uint64_t after = 42 * GiB - (uint64_t) (16.91 * GiB) - (uint64_t) (3.95 * GiB);
    check(!ple_auto_ram(true, true, after, reserve, table), "near the line after the experts and the pool: direct");
    check(ple_auto_ram(true, true, after + 4 * GiB, reserve, table), "4 GiB more: RAM");
    // the effective room unknown (a container limit whose usage cannot be read): direct, whatever the host shows
    check(!ple_auto_ram(true, false, 60 * GiB, reserve, table), "the RAM this process may use is unknown: direct");
    check(!ple_auto_ram(true, false, 0, reserve, table), "no reading at all: direct");
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
