// tests/models/qwen4exp/kv_disk_options_test.cpp - CLI validation coverage for --kv-disk (CPU only).
#include "basalt/models/qwen4exp/options.hpp"
#include "models/qwen4exp/cli/options.hpp"

#include <cstdio>
#include <cstring>
#include <string>

namespace {

using basalt::models::qwen4exp::Options;
namespace cli = basalt::models::qwen4exp::cli;
using basalt::program::GpuMode;

Options base_valid() {
    Options o;
    o.kv = "int8";
    o.kv_resident = 32768;
    o.kv_disk = "/tmp/basalt_kv_disk_test";
    o.max_running = 1;
    o.batch = 0;
    o.conversation_cache_mib = 0;
    o.conversation_cache_disk_mib = 0;
    return o;
}

bool expect_null(const Options& o, bool split, const char* label) {
    const char* err = cli::kv_disk_error(o, split);
    if (err != nullptr) {
        std::fprintf(stderr, "FAIL %s: expected accepted, got '%s'\n", label, err);
        return false;
    }
    return true;
}

bool expect_err(const Options& o, bool split, const char* substr, const char* label) {
    const char* err = cli::kv_disk_error(o, split);
    if (err == nullptr) {
        std::fprintf(stderr, "FAIL %s: expected error containing '%s', got nullptr\n", label, substr);
        return false;
    }
    if (std::strstr(err, substr) == nullptr) {
        std::fprintf(stderr, "FAIL %s: expected '%s' in '%s'\n", label, substr, err);
        return false;
    }
    return true;
}

}  // namespace

int main() {
    int fail = 0;

    // Without --kv-disk, non-int8 or missing kv_resident remains valid.
    {
        Options o;
        o.kv = "nvfp4";
        o.kv_resident = 0;
        if (!expect_null(o, true, "disabled kv-disk")) ++fail;
    }

    // Valid INT8 single-GPU configuration.
    if (!expect_null(base_valid(), false, "valid int8 single GPU")) ++fail;

    // Non-INT8 KV formats rejected when --kv-disk is set.
    for (const char* kv : {"fp16", "nvfp4", "k8v4", "k8v5"}) {
        Options o = base_valid();
        o.kv = kv;
        if (!expect_err(o, false, "--kv int8", kv)) ++fail;
    }

    // Missing or too-small --kv-resident rejected (no implicit default).
    {
        Options o = base_valid();
        o.kv_resident = 0;
        if (!expect_err(o, false, "positive --kv-resident", "zero resident")) ++fail;
        o.kv_resident = 16384;
        if (!expect_err(o, false, "20480", "below min resident")) ++fail;
    }

    // Concurrent slots accepted: each session owns its own KvDiskBacking and the planner charges the
    // tier once per slot.  Conversation parking is still rejected below (no disk-backed KV snapshot).
    {
        Options o = base_valid();
        o.max_running = 2;
        if (!expect_null(o, false, "max_running=2")) ++fail;
    }
    {
        Options o = base_valid();
        o.batch = 2;
        if (!expect_null(o, false, "batch=2")) ++fail;
    }

    // Conversation parking/restoration rejected.
    {
        Options o = base_valid();
        o.conversation_cache_mib = 512;
        if (!expect_err(o, false, "conversation parking", "ram parking")) ++fail;
    }
    {
        Options o = base_valid();
        o.conversation_cache_disk_mib = 1024;
        if (!expect_err(o, false, "conversation parking", "disk parking")) ++fail;
    }

    // Split mode and diag_gpu_same rejected.
    if (!expect_err(base_valid(), true, "split", "split_mode")) ++fail;
    {
        Options o = base_valid();
        o.diag_gpu_same = true;
        if (!expect_err(o, false, "split", "diag_gpu_same")) ++fail;
    }

    // Multi-GPU peer requires --no-prompt-split.
    {
        Options o = base_valid();
        o.gpus.mode = GpuMode::Peer;
        o.gpus.cards.resize(2);
        o.no_prompt_split = false;
        if (!expect_err(o, false, "--no-prompt-split", "peer without no-prompt-split")) ++fail;
        o.no_prompt_split = true;
        if (!expect_null(o, false, "peer with no-prompt-split")) ++fail;
    }

    std::printf("qwen4exp_kv_disk_options_test: %s\n", fail == 0 ? "PASS" : "FAIL");
    return fail == 0 ? 0 : 1;
}
