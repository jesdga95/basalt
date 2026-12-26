// tests/models/qwen4exp/cli/kv_batch_test.cpp - which --kv formats run their slots' rows in shared windows (the rest take turns)
#include "models/qwen4exp/cli/kv_batch.hpp"

#include <cstdio>

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

int main() {
    using basalt::models::qwen4exp::cli::batch_slots_off_reason;
    using basalt::models::qwen4exp::cli::kv_has_batch_kernels;
    check(kv_has_batch_kernels("int8", 0), "int8 runs shared windows");
    check(kv_has_batch_kernels("int8", 1024), "a resident-budget int8 runs shared windows");
    check(kv_has_batch_kernels("fp16", 0), "a resident fp16 runs shared windows");
    check(!kv_has_batch_kernels("fp16", 1024), "a streamed fp16 takes turns");
    check(kv_has_batch_kernels("k8v5", 0), "k8v5 runs shared windows");
    check(kv_has_batch_kernels("k8v5", 1024), "a resident-budget k8v5 runs shared windows");
    check(kv_has_batch_kernels("nvfp4", 0), "a resident nvfp4 runs shared windows (rotated keys, gated in the merge)");
    check(kv_has_batch_kernels("nvfp4", 20480), "a streamed nvfp4 runs shared windows");
    check(!kv_has_batch_kernels("k8v4", 0), "k8v4 has no segment attention: it takes turns");

    check(batch_slots_off_reason(false, 2, false, false, "int8", 0) != nullptr, "slots require --serve");
    check(batch_slots_off_reason(true, -1, false, false, "int8", 0) != nullptr, "slots require batch >= 1");
    check(batch_slots_off_reason(true, 2, true, false, "int8", 0) != nullptr, "slots require separate split GPUs");
    check(batch_slots_off_reason(true, 2, false, false, "k8v4", 0) == nullptr, "single GPU k8v4 keeps slots to take turns");
    check(batch_slots_off_reason(true, 2, false, false, "fp16", 1024) == nullptr, "single GPU streamed fp16 keeps slots to take turns");
    check(batch_slots_off_reason(true, 2, false, true, "int8", 0) == nullptr, "layer split int8 keeps slots");
    check(batch_slots_off_reason(true, 2, false, true, "int8", 1024) == nullptr, "layer split streamed int8 keeps slots");
    check(batch_slots_off_reason(true, 2, false, true, "k8v5", 0) == nullptr, "layer split k8v5 keeps slots");
    check(batch_slots_off_reason(true, 2, false, true, "k8v5", 1024) == nullptr, "layer split streamed k8v5 keeps slots");
    check(batch_slots_off_reason(true, 2, false, true, "nvfp4", 0) == nullptr, "layer split nvfp4 keeps slots");
    check(batch_slots_off_reason(true, 2, false, true, "nvfp4", 20480) == nullptr, "layer split streamed nvfp4 keeps slots");
    check(batch_slots_off_reason(true, 2, false, true, "fp16", 0) == nullptr, "layer split resident fp16 keeps slots");
    check(batch_slots_off_reason(true, 2, false, true, "k8v4", 0) != nullptr, "layer split k8v4 falls back to solo");
    check(batch_slots_off_reason(true, 2, false, true, "fp16", 1024) != nullptr, "layer split streamed fp16 falls back to solo");

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
