// tests/models/qwen4exp/cli/kv_ram_pool_test.cpp - which starts may share their streamed K/V's RAM (--kv-ram-pool-mib)
#include "models/qwen4exp/cli/options.hpp"

#include "basalt/models/qwen4exp/options.hpp"

#include <cstdio>
#include <functional>

namespace q4 = basalt::models::qwen4exp;

static int failures = 0;

static void check(const char* what, bool accepted, const std::function<void(q4::Options&)>& change) {
    q4::Options o;
    o.serve = true;
    o.kv = "int8";
    o.max_context = 65536;
    o.kv_resident = 20480;
    o.kv_ram_pool_mib = 4096;
    change(o);
    const bool ok = !q4::cli::validate_kv_streaming(o).has_value() == accepted;
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

int main() {
    check("a served start that streams int8 may share its RAM", true, [](q4::Options&) {});
    for (const char* kv : {"fp16", "nvfp4", "q4_0"}) check(kv, true, [&](q4::Options& o) { o.kv = kv; });
    check("no pool leaves a one-shot run alone", true, [](q4::Options& o) { o.kv_ram_pool_mib = 0, o.serve = false; });
    check("a negative pool is refused", false, [](q4::Options& o) { o.kv_ram_pool_mib = -1; });
    check("a pool past what bytes count is refused", false, [](q4::Options& o) { o.kv_ram_pool_mib = int64_t{1} << 44; });
    check("a one-shot run is refused", false, [](q4::Options& o) { o.serve = false; });
    check("K/V that stays in VRAM is refused", false, [](q4::Options& o) { o.kv_resident = 0; });
    check("a context the resident cells cover is refused", false, [](q4::Options& o) { o.max_context = 20480; });
    check("a budget under the least resident cells counts as those", false,
          [](q4::Options& o) { o.kv_resident = 8192, o.max_context = 16384; });
    check("k8v5 is refused", false, [](q4::Options& o) { o.kv = "k8v5"; });
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
