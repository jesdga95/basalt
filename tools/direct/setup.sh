#!/usr/bin/env bash
# Prepares --drive-map (docs/low-ram.md): the kernel module, read-only views of the pack's extents, and the map.
#   sudo tools/direct/setup.sh PACK.basalt MAP     for the user who called sudo, until the next restart
#   sudo tools/direct/setup.sh off MAP             takes the access back and unloads the module
# Writes views that expose only the pack's extents; refuses if it cannot. Read docs/low-ram.md on a shared machine.
# A raw-drive map written by the old script has its raw ACLs removed once the new map is published.
set -euo pipefail
here=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
[ $# -eq 2 ] && [ "$(id -u)" = 0 ] || { sed -n '2,5s/^# \{0,1\}//p' "$0"; exit 1; }
user=${SUDO_USER:-root}
build= tmp= published=0 finished=0 oldd=
views=()
cleanup() {
    if [ -n "$tmp" ]; then rm -f "$tmp"; fi
    if [ -n "$build" ]; then rm -rf "$build"; fi
    if [ "$finished" != 1 ]; then
        for v in "${views[@]}"; do dmsetup remove "$v" >/dev/null 2>&1 || true; done
        if [ "$published" = 1 ]; then rm -f "$2"; fi
    fi
    return 0
}
trap cleanup EXIT
drives() { python3 -Ic 'import re,struct,sys
d=open(sys.argv[1],"rb").read(32)
if len(d)!=32 or d[:8]!=b"PUMICE01": raise SystemExit(1)
n=struct.unpack("<8sQQQ",d)[3]
if not 1<=n<=8: raise SystemExit(1)
f=open(sys.argv[1],"rb"); f.seek(32); out=[]
for _ in range(n):
    path=f.read(64).split(b"\0",1)[0].decode("ascii")
    if not re.fullmatch("/dev/mapper/basalt-[0-9a-f]{16}-[0-9]+",path) and not re.fullmatch("/dev/[A-Za-z0-9._-]+",path): raise SystemExit(1)
    out.append(path)
print(*out)' "$1"; }
if [ "$1" = off ]; then
    rc=0
    if [ -f "$2" ]; then
        dlist=$(drives "$2") || { echo "setup: $2 is not a valid map; touching nothing" >&2; exit 1; }
        for d in $dlist; do
            setfacl -x "u:$user" "$d" || true
            if [[ "$d" =~ ^/dev/mapper/basalt-[0-9a-f]{16}-[0-9]+$ ]]; then
                if command -v dmsetup >/dev/null; then
                    dmsetup remove "${d#/dev/mapper/}" || { echo "setup: cannot remove $d; stop its users first, or restart" >&2; rc=1; }
                else
                    echo "setup: dmsetup is missing; cannot remove $d; restart to drop it" >&2; rc=1
                fi
            elif [[ "$d" =~ ^/dev/[A-Za-z0-9._-]+$ ]]; then
                :
            else
                echo "setup: $2 names an unsafe path $d; not removing anything" >&2; rc=1
            fi
        done
    fi
    if grep -q '^bardma ' /proc/modules; then rmmod bardma; fi
    exit "$rc"
fi
command -v setfacl >/dev/null || { echo "setup: setfacl is missing (package acl)" >&2; exit 1; }
command -v dmsetup >/dev/null || { echo "setup: dmsetup is missing (package lvm2 or libdevmapper)" >&2; exit 1; }
if [ -f "$2" ]; then oldd=$(drives "$2" 2>/dev/null || true); fi
if ! grep -q '^bardma ' /proc/modules; then
    # built for the running kernel in a folder only root writes
    build=$(mktemp -d /run/bardma.XXXXXX)
    cp "$here/bardma.c" "$here/Makefile" "$build/"
    flags=; if grep -q CONFIG_CC_IS_CLANG=y "/lib/modules/$(uname -r)/build/.config" 2>/dev/null; then flags=LLVM=1; fi
    make -s -C "$build" KFLAGS="$flags"
    insmod "$build/bardma.ko"
fi
tmp=$(mktemp "$2.XXXXXX")
python3 -I "$here/make_map.py" "$1" "$tmp"
python3 -I "$here/isolate.py" "$tmp" "$1" "$user"
for d in $(drives "$tmp"); do
    case "$d" in /dev/mapper/basalt-*) views+=("${d##*/}") ;; esac
done
[ "${#views[@]}" -gt 0 ] || { echo "setup: the map does not name any read-only views; refusing" >&2; exit 1; }
acl_ok=1
for d in $(drives "$tmp"); do
    if ! setfacl -m "u:$user:r" "$d"; then acl_ok=0; break; fi
done
if [ "$acl_ok" != 1 ]; then echo "setup: cannot grant access to the pack's views; stopped" >&2; exit 1; fi
chown "$user" "$tmp" /dev/bardma
mv -f "$tmp" "$2"
tmp= published=1 finished=1
for d in $oldd; do
    case "$d" in
        /dev/mapper/basalt-*) ;;
        /dev/[A-Za-z0-9._-]*) setfacl -x "u:$user" "$d" || true ;;
    esac
done
echo "ready: basalt serve ... --low-ram --drive-map $2"
