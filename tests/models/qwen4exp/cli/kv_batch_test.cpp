// tests/models/qwen4exp/cli/kv_batch_test.cpp - which --kv formats run their slots' rows in shared windows (the rest take turns)
#include "models/qwen4exp/cli/kv_batch.hpp"

#include <cstdio>

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

int main() {
    using basalt::models::qwen4exp::cli::kv_has_batch_kernels;
    check(kv_has_batch_kernels("int8", 0), "int8 runs shared windows");
    check(kv_has_batch_kernels("int8", 1024), "a resident-budget int8 runs shared windows");
    check(kv_has_batch_kernels("fp16", 0), "a resident fp16 runs shared windows");
    check(!kv_has_batch_kernels("fp16", 1024), "a streamed fp16 takes turns");
    check(kv_has_batch_kernels("k8v5", 0), "k8v5 runs shared windows");
    check(kv_has_batch_kernels("k8v5", 1024), "a resident-budget k8v5 runs shared windows");
    check(kv_has_batch_kernels("nvfp4", 0), "a resident nvfp4 runs shared windows (rotated keys, gated in the merge)");
    check(kv_has_batch_kernels("nvfp4", 20480), "a streamed nvfp4 runs shared windows");
    check(kv_has_batch_kernels("q4_0", 0), "a resident q4_0 runs shared windows (rotated keys, gated in the merge)");
    check(kv_has_batch_kernels("q4_0", 20480), "a streamed q4_0 runs shared windows");
    check(!kv_has_batch_kernels("nvfp4-direct", 0), "an unrotated nvfp4-direct takes turns");
    check(!kv_has_batch_kernels("k8v4", 0), "k8v4 has no segment attention: it takes turns");
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
