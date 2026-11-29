#!/usr/bin/env bash
# Run a GPU parity test under compute-sanitizer with a byte-granular guard band, after proving the guard band is
# live.
#
# A tail over-read is a read past the last byte a tensor owns. The driver hands out device memory in 2 MiB slabs, so
# a plain `--tool memcheck` misses an over-read that lands in a neighbouring allocation's bytes: the address is legal
# and the run stays green. `--padding 65536` puts a 64 KiB guard band after every allocation, tracked at byte
# granularity, so one byte past the end is an invalid access.
#
# The guard band can also be silently absent: a sanitizer that failed to attach, or a test that allocated its tensors
# out of one shared arena (an internal boundary has no redzone however the sanitizer is configured). So the run
# starts with two controls, and both must fault before a parity run is believed:
#
#   --red-control   a one-byte over-read past a 17-byte allocation. Only the sanitizer running the device code can
#                   catch this one, so a miss means the sanitizer never ran.
#   --band-control  a one-byte over-read past a 2 MiB allocation. The driver serves that from a 2 MiB slab, so
#                   without the guard band the byte past its end is another allocation's byte and the read is legal.
#                   A miss here means the guard band is not in effect however healthy the sanitizer looks.
#
# Usage: tools/run_sanitizer.sh <parity-test-binary> [args...]
#   e.g. tools/run_sanitizer.sh build/s2_expert_grouped_parity --selftest
#
# Needs a GPU. The sanitizer is not available in CI, which is why this is a script under tools/ and not a test: the
# parity binaries themselves are the same ones ctest runs.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ $# -lt 1 ]]; then
    echo "usage: tools/run_sanitizer.sh <parity-test-binary> [args...]" >&2
    exit 2
fi

target=$1
shift
if [[ ! -x "$target" ]]; then
    echo "run_sanitizer: $target is not an executable; build it first." >&2
    exit 2
fi

# The sanitizer is not part of every toolkit, and the copy in the PATH may predate the guard-band option. Take the
# newest one that has it.
sanitizer=""
for candidate in \
    "${COMPUTE_SANITIZER:-}" \
    /usr/local/cuda-13.0/bin/compute-sanitizer \
    /usr/local/cuda-12.8/bin/compute-sanitizer \
    /usr/local/cuda/bin/compute-sanitizer \
    /usr/bin/compute-sanitizer; do
    [[ -n "$candidate" && -x "$candidate" ]] || continue
    if "$candidate" --help 2>&1 | grep -q -- '--padding'; then
        sanitizer=$candidate
        break
    fi
done
if [[ -z "$sanitizer" ]]; then
    echo "run_sanitizer: no compute-sanitizer with --padding was found." >&2
    echo "  Set COMPUTE_SANITIZER to a binary that has it, or install a toolkit that ships one." >&2
    exit 2
fi

padding=${SANITIZER_PADDING:-65536}
control=$(dirname "$0")/../build/bin/red_control
if [[ ! -x "$control" ]]; then
    control=$(dirname "$0")/../build/red_control
fi
if [[ ! -x "$control" ]]; then
    echo "run_sanitizer: red_control was not built; the control cannot prove the guard band is live." >&2
    exit 2
fi

echo "run_sanitizer: $sanitizer --padding $padding"

log=$(mktemp)
trap 'rm -f "$log"' EXIT

# Runs the control under the sanitizer and checks that it reported the planted one-byte over-read.
# $1 is the control's flag, $2 is what the control proves.
run_control() {
    local flag=$1 what=$2
    echo "run_sanitizer: the $what control"
    set +e
    "$sanitizer" --tool memcheck --padding "$padding" --leak-check no "$control" "$flag" >"$log" 2>&1
    local status=$?
    set -e
    if ! grep -q 'Invalid __global__ read of size 1' "$log"; then
        echo "run_sanitizer: the $what control did NOT report a one-byte over-read, so $what is not" >&2
        echo "  what it must be, and a clean parity run below would mean nothing. Sanitizer output:" >&2
        sed 's/^/  /' "$log" >&2
        exit 1
    fi
    if [[ $status -eq 0 ]]; then
        echo "run_sanitizer: the $what control reported the over-read but exited 0; that is not a pass." >&2
        exit 1
    fi
    echo "run_sanitizer: the $what control faulted as it must"
}

# ---- 1. the sanitizer is running the device code, and the guard band is live.
run_control --red-control "sanitizer"
run_control --band-control "guard band"

# ---- 2. the clean control: a read inside the allocation must stay clean.
# The sanitizer's exit status is the target's own, so the error count it prints is what says the run was clean.
echo "run_sanitizer: the clean control"
set +e
"$sanitizer" --tool memcheck --padding "$padding" --leak-check no "$control" >"$log" 2>&1
clean_status=$?
set -e
if [[ $clean_status -ne 0 ]]; then
    echo "run_sanitizer: the clean control failed, so the sanitizer is flagging valid reads." >&2
    sed 's/^/  /' "$log" >&2
    exit 1
fi
if ! grep -q 'ERROR SUMMARY: 0 errors' "$log"; then
    echo "run_sanitizer: the clean control reported sanitizer errors, so it is not clean." >&2
    sed 's/^/  /' "$log" >&2
    exit 1
fi
echo "run_sanitizer: clean control is clean"

# ---- 3. the parity test itself.
# The sanitizer's exit status is the target's own, so a target that trips an over-read and still exits 0 would
# be reported as a pass.  The error count the sanitizer prints is what says the run was clean, so that is what
# is checked here, and the target's status is checked as well.
echo "run_sanitizer: $target $@"
set +e
"$sanitizer" --tool memcheck --padding "$padding" --leak-check no "$target" "$@" 2>&1 | tee "$log"
status=${PIPESTATUS[0]}
set -e
if [[ $status -ne 0 ]]; then
    echo "run_sanitizer: $target failed under the sanitizer (exit $status)." >&2
    exit $status
fi
if ! grep -q 'ERROR SUMMARY: 0 errors' "$log"; then
    echo "run_sanitizer: $target reported sanitizer errors, so the run is not clean." >&2
    grep -E 'ERROR SUMMARY|Invalid |out of bounds' "$log" >&2 || true
    exit 1
fi
echo "run_sanitizer: $target passed with the guard band live"
