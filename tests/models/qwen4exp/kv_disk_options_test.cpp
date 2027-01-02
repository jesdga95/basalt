// tests/models/qwen4exp/kv_disk_options_test.cpp - CLI validation coverage for --kv-disk (CPU only).
#include "basalt/models/qwen4exp/options.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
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

    // Unquantized FP16 KV and packed NVFP4 KV are accepted with --kv-disk too (the disk tier stores both).
    {
        Options o = base_valid();
        o.kv = "fp16";
        if (!expect_null(o, false, "valid fp16 single GPU")) ++fail;
    }
    {
        Options o = base_valid();
        o.kv = "nvfp4";
        if (!expect_null(o, false, "valid nvfp4 single GPU")) ++fail;
        o.kv_resident = 0;
        if (!expect_err(o, false, "positive --kv-resident", "nvfp4 zero resident")) ++fail;
        o.kv_resident = 16384;
        if (!expect_err(o, false, "20480", "nvfp4 below min resident")) ++fail;
    }

    // KV formats without a disk store stay rejected when --kv-disk is set.
    for (const char* kv : {"k8v4", "k8v5"}) {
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

    // A wider verify window raises the floor to its rows x 514 blocks as cells (kv_stream.hpp); the message
    // names the run's own minimum, not main's fixed 20,480.  Default flags keep the 8-row window.
    {
        Options o = base_valid();
        o.spec = 16;   // prompt lookup's 2-row bonus: an 18-row window
        o.kv_resident = 18 * 514 * 4;
        if (!expect_null(o, false, "exactly the 18-row minimum")) ++fail;
        o.kv_resident = 18 * 514 * 4 - 1;
        if (!expect_err(o, false, "37008", "one under the 18-row minimum")) ++fail;
    }
    {
        Options o = base_valid();
        o.spec = 30;
        o.suffix_draft = 0;   // no bonus: the window is the spec's own 30 rows
        o.kv_resident = 30 * 514 * 4;
        if (!expect_null(o, false, "no bonus: the spec's own rows")) ++fail;
        o.suffix_draft = 3;
        o.kv_resident = 32 * 514 * 4;   // the bonus clamps at the window's 32 rows
        if (!expect_null(o, false, "wide spec: the window's 32 rows")) ++fail;
        o.kv_resident = 32 * 514 * 4 - 1;
        if (!expect_err(o, false, "65792", "one under the 32-row minimum")) ++fail;
    }
    {
        // qsa_kv_resident_min_for_rows: main's 20,480 stays the floor at 8 rows and below
        if (basalt::core::qsa_kv_resident_min_for_rows(4) != 20480 ||
            basalt::core::qsa_kv_resident_min_for_rows(8) != 20480 ||
            basalt::core::qsa_kv_resident_min_for_rows(12) != 12 * 514 * 4) {
            std::fprintf(stderr, "FAIL resident min for rows\n");
            ++fail;
        }
    }

    // A start that turns its batch slots off after the sessions' streamed KV was sized brings --spec back into
    // the window those page tables resolve: sized for 16 rows at batch 4, the solo run comes back to 16 - and a
    // batched start that already fits is untouched, as is a whole-cache run whose every block is on the card.
    {
        basalt::core::qsa_set_kv_window_rows(16);
        Options o = base_valid();
        o.kv_resident = 16 * 514 * 4;
        o.max_context = 131072;
        o.spec = 32;
        o.batch = 0;   // slots off: a solo window of 32 rows over tables sized for 16
        cli::narrow_kv_window_to_sessions(o);
        if (o.spec != 16) {
            std::fprintf(stderr, "FAIL slots off: spec %d, want 16\n", o.spec);
            ++fail;
        }
        o.spec = 32;
        o.batch = 4;   // the batched start stays: its segments already fit the sized window
        cli::narrow_kv_window_to_sessions(o);
        if (o.spec != 32) {
            std::fprintf(stderr, "FAIL slots on: spec %d, want 32\n", o.spec);
            ++fail;
        }
        o.spec = 32;
        o.batch = 0;
        o.kv_resident = 0;   // no streaming: every block resolves, no width to keep
        cli::narrow_kv_window_to_sessions(o);
        if (o.spec != 32) {
            std::fprintf(stderr, "FAIL whole cache: spec %d, want 32\n", o.spec);
            ++fail;
        }
        basalt::core::qsa_set_kv_window_rows(0);
    }

    // --spec past the verify window's rows is refused for the CLI and for --gpu-plan alike: the auto-sized cache
    // narrows o.spec before validate_generation_options would read it, so the check comes before normalize.
    {
        Options o = base_valid();   // suffix_draft's default 3: lookup's bonus rides along at spec >= 2
        bool bad = false;
        for (int s : {33, 100}) {
            o.spec = s;
            const char* err = cli::spec_window_error(o);
            if (err == nullptr || std::strstr(err, "at most 32") == nullptr) {
                std::fprintf(stderr, "FAIL --spec %d: got '%s'\n", s, err != nullptr ? err : "accepted");
                bad = true;
            }
        }
        o.spec = 32;
        if (cli::spec_window_error(o) != nullptr) {
            std::fprintf(stderr, "FAIL --spec 32 rejected\n");
            bad = true;
        }
        o.spec = 33;
        o.suffix_draft = 0;   // no lookup: the cap stands on its own
        if (cli::spec_window_error(o) == nullptr) {
            std::fprintf(stderr, "FAIL --spec 33 without lookup accepted\n");
            bad = true;
        }
        if (bad) ++fail;
    }

    // Concurrent slots are accepted with --kv-disk and size their shared VRAM resident floor to the batch verify window.
    {
        Options o = base_valid();
        o.max_running = 2;
        o.spec = 8;   // verify_window_rows(2, 8) = 16 -> 16 * 514 * 4 = 32,896 cells
        o.kv_resident = 16 * 514 * 4;
        if (!expect_null(o, false, "max_running=2 at batch minimum")) ++fail;
        o.kv_resident = 16 * 514 * 4 - 1;
        if (!expect_err(o, false, "32896", "max_running=2 below batch minimum")) ++fail;
    }
    {
        Options o = base_valid();
        o.batch = 4;
        o.spec = 5;   // verify_window_rows(4, 5) = 20 -> 20 * 514 * 4 = 41,120 cells
        o.kv = "fp16";
        o.kv_resident = 20 * 514 * 4;
        if (!expect_null(o, false, "batch=4 fp16 at batch minimum")) ++fail;
        o.kv_resident = 20 * 514 * 4 - 1;
        if (!expect_err(o, false, "41120", "batch=4 fp16 below batch minimum")) ++fail;
    }
    {
        Options o = base_valid();
        o.batch = 4;
        o.spec = 1;   // verify_window_rows(4, 1) = 4 -> floor stays at 20,480 cells
        o.kv_resident = 20480;
        if (!expect_null(o, false, "batch=4 spec=1 at floor 20480")) ++fail;
    }

    // Only INT8 and FP16 have disk snapshot readers and writers.
    for (const char* kv : {"int8", "fp16", "nvfp4"}) {
        for (const bool disk : {false, true}) {
            Options o = base_valid();
            o.kv = kv;
            if (disk) o.conversation_cache_disk_mib = 1024;
            else o.conversation_cache_mib = 512;
            const char* label = disk ? "disk parking" : "RAM parking";
            if (o.kv == "nvfp4") {
                if (!expect_err(o, false, "conversation parking", label)) ++fail;
            } else if (!expect_null(o, false, label)) ++fail;
            o.max_running = 2;
            o.kv_resident = 65536;
            if (!expect_err(o, false, "conversation parking", label)) ++fail;
        }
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
