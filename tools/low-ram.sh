#!/usr/bin/env bash
# tools/low-ram.sh PACK.basalt [serve flags...]: prepares the direct path when it can (docs/low-ram.md) and starts the server.
# MAP=FILE names the map (default: beside the start folder, by the pack's name); DIRECT=0 leaves the direct path out.
set -euo pipefail
root=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
[ $# -ge 1 ] && [ -f "$1" ] || { sed -n '2,3s/^# //p' "$0"; exit 1; }
pack=$(readlink -f "$1"); shift
map=${MAP:-$PWD/$(basename "$pack" .basalt).map}
args=(--low-ram)
# RAM for the experts: what is free, less 8 GiB for the system and the engine's buffers
case " $* " in *" --resident-budget-gib "*) ;; *)
    free=$(awk '/^MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
    [ "$free" -gt 24 ] && args+=(--resident-budget-gib $((free - 8))) ;;
esac
usable() {   # the map is newer than the pack, the module is loaded and the drives can be read
    [ -r "$map" ] && [ "$map" -nt "$pack" ] && [ -w /dev/bardma ] && python3 -Ic 'import os, struct, sys
f = open(sys.argv[1], "rb"); n = struct.unpack("<8sQQQ", f.read(32))[3]
sys.exit(not all(os.access(f.read(64).rstrip(b"\0").decode(), os.R_OK) for _ in range(n)))' "$map"
}
if [ "${DIRECT:-1}" = 1 ]; then
    usable || sudo "$root/tools/direct/setup.sh" "$pack" "$map" || echo "low-ram: no direct path; the experts go through RAM" >&2
    if usable; then args+=(--drive-map "$map"); fi
fi
exec "$root/bin/basalt" serve "$pack" "${args[@]}" "$@"
