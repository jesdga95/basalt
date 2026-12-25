#!/usr/bin/env bash
# Prepares --drive-map (docs/low-ram.md): the kernel module, read access to the pack's raw drives, and the map.
#   sudo tools/direct/setup.sh PACK.basalt MAP     for the user who called sudo, until the next restart
#   sudo tools/direct/setup.sh off MAP             takes the access back and unloads the module
# Read access to a raw drive is read access to every file on it: see docs/low-ram.md before running this on a shared machine.
set -euo pipefail
here=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
[ $# -eq 2 ] && [ "$(id -u)" = 0 ] || { sed -n '2,5s/^# \{0,1\}//p' "$0"; exit 1; }
user=${SUDO_USER:-root}
drives() { python3 -Ic 'import struct,sys
f=open(sys.argv[1],"rb"); n=struct.unpack("<8sQQQ",f.read(32))[3]
print(*[f.read(64).rstrip(b"\0").decode() for _ in range(n)])' "$1"; }
if [ "$1" = off ]; then
    if [ -f "$2" ]; then for d in $(drives "$2"); do setfacl -x "u:$user" "$d" || true; done; fi
    if grep -q '^bardma ' /proc/modules; then rmmod bardma; fi
    exit 0
fi
command -v setfacl >/dev/null || { echo "setup: setfacl is missing (package acl)" >&2; exit 1; }
if ! grep -q '^bardma ' /proc/modules; then
    # built for the running kernel in a folder only root writes
    build=$(mktemp -d /run/bardma.XXXXXX)
    trap 'rm -rf "$build"' EXIT
    cp "$here/bardma.c" "$here/Makefile" "$build/"
    flags=; if grep -q CONFIG_CC_IS_CLANG=y "/lib/modules/$(uname -r)/build/.config" 2>/dev/null; then flags=LLVM=1; fi
    make -s -C "$build" KFLAGS="$flags"
    insmod "$build/bardma.ko"
fi
chown "$user" /dev/bardma
python3 -I "$here/make_map.py" "$1" "$2"
chown "$user" "$2"
for d in $(drives "$2"); do setfacl -m "u:$user:r" "$d"; done
echo "ready: basalt serve ... --low-ram --drive-map $2"
