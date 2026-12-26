#!/usr/bin/env bash
# Prepares --drive-map: the kernel module, read-only views of the pack's extents, and the map.
#   sudo tools/direct/setup.sh PACK.basalt MAP     for the user who called sudo, until the next restart
#   sudo tools/direct/setup.sh off MAP             takes the access back and unloads the module
# Writes views that expose only the pack's extents; refuses if it cannot.
# A raw-drive map written by the old script has its raw ACLs removed once the new map is published.
set -euo pipefail
here=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
[ $# -eq 2 ] && [ "$(id -u)" = 0 ] || { sed -n '2,5s/^# \{0,1\}//p' "$0"; exit 1; }
user=${SUDO_USER:-root}
build= tmp= snap_dir= published=0 publish_started=0 finished=0 isolate_started=0 oldd= dev_owner=
old_views=() old_tables=() new_views=()

drives() { python3 -Ic 'import re,struct,sys
data=open(sys.argv[1],"rb").read()
if len(data)<32 or data[:8]!=b"PUMICE01": raise SystemExit(1)
pieces,size,n=struct.unpack_from("<QQQ",data,8)
if not 1<=n<=8 or size<=0 or pieces<=0 or pieces>size//512+1: raise SystemExit(1)
head=32+64*n
if head+32*pieces!=len(data): raise SystemExit(1)
out=[]
for i in range(n):
    row=data[32+64*i:96+64*i]
    k=row.find(b"\0")
    if k<1 or any(row[k+1:]): raise SystemExit(1)
    raw=row[:k]
    if any(c<0x20 or c>0x7e for c in raw): raise SystemExit(1)
    path=raw.decode("ascii")
    if not (re.fullmatch(r"/dev/mapper/basalt-[0-9a-f]{16}-[0-7]",path) or (re.fullmatch(r"/dev/[A-Za-z0-9._-]+",path) and path not in ("/dev/.","/dev/.."))): raise SystemExit(1)
    out.append(path)
for i in range(pieces):
    d=struct.unpack_from("<QQQQ",data,head+32*i)[2]
    if d>=n: raise SystemExit(1)
print(*out)' "$1"; }

if [ "$1" = off ]; then
    rc=0
    if [ -f "$2" ]; then
        dlist=$(drives "$2") || { echo "setup: $2 is not a valid map; touching nothing" >&2; exit 1; }
        for d in $dlist; do
            setfacl -x "u:$user" "$d" || true
            if [[ "$d" =~ ^/dev/mapper/basalt-[0-9a-f]{16}-[0-7]$ ]]; then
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
    if grep -q '^bardma ' /proc/modules; then
        if ! rmmod bardma; then echo "setup: cannot unload bardma" >&2; rc=1; fi
    fi
    exit "$rc"
fi
command -v setfacl >/dev/null || { echo "setup: setfacl is missing (package acl)" >&2; exit 1; }
command -v dmsetup >/dev/null || { echo "setup: dmsetup is missing (package lvm2 or libdevmapper)" >&2; exit 1; }

wait_view() {
    local name=$1 path=$2 i
    for ((i=0; i<30; i++)); do
        if [ -b "$path" ]; then return 0; fi
        sleep 0.1
    done
    dmsetup mknodes "$name" >/dev/null 2>&1 || true
    for ((i=0; i<20; i++)); do
        if [ -b "$path" ]; then return 0; fi
        sleep 0.1
    done
    return 1
}

contains() {
    local needle=$1 item
    shift
    for item in "$@"; do
        if [ "$item" = "$needle" ]; then return 0; fi
    done
    return 1
}

remove_stale() {
    local name=$1
    if contains "$name" "${new_views[@]}"; then return 0; fi
    if ! dmsetup info "$name" >/dev/null 2>&1; then return 0; fi
    if dmsetup remove "$name" >/dev/null 2>&1; then return 0; fi
    echo "setup: the new map is published, but the stale view $name is in use and could not be removed; stop its users" >&2
    return 1
}

cleanup_stale() {
    local d name prefix i rc=0
    for d in $oldd; do
        case "$d" in
            /dev/mapper/basalt-*)
                name=${d#/dev/mapper/}
                if ! remove_stale "$name"; then rc=1; fi
                ;;
        esac
    done
    prefix=${new_views[0]%-*}
    for i in 0 1 2 3 4 5 6 7; do
        if ! remove_stale "$prefix-$i"; then rc=1; fi
    done
    return "$rc"
}

snapshot_old_views() {
    local d name table
    for d in $oldd; do
        case "$d" in
            /dev/mapper/basalt-*)
                name=${d#/dev/mapper/}
                if dmsetup info "$name" >/dev/null 2>&1; then
                    if ! table=$(dmsetup table "$name"); then
                        echo "setup: cannot read the existing view $name; touching nothing" >&2
                        return 1
                    fi
                    if [ -z "$table" ]; then
                        echo "setup: the existing view $name has no table; touching nothing" >&2
                        return 1
                    fi
                    old_views+=("$name")
                    old_tables+=("$table")
                fi
                ;;
        esac
    done
    return 0
}

restore_old_views() {
    local rc=0 i name path table current
    for i in "${!old_views[@]}"; do
        name=${old_views[$i]}
        table=${old_tables[$i]}
        path=/dev/mapper/$name
        if dmsetup info "$name" >/dev/null 2>&1; then
            current=$(dmsetup table "$name" 2>/dev/null || true)
            if [ -n "$current" ] && [ "$current" = "$table" ]; then
                continue
            fi
            if ! dmsetup remove "$name" >/dev/null 2>&1; then
                echo "setup: rollback could not remove view $name to restore its old table" >&2
                rc=1
                continue
            fi
        fi
        if ! dmsetup create "$name" --readonly --addnodeoncreate >/dev/null 2>&1 <<< "$table"; then
            echo "setup: rollback could not recreate old view $name" >&2
            rc=1
            continue
        fi
        if ! wait_view "$name" "$path"; then
            echo "setup: rollback recreated $name, but its node did not appear at $path" >&2
            rc=1
            continue
        fi
        if ! setfacl -m "u:$user:r" "$path" >/dev/null 2>&1; then
            echo "setup: rollback restored view $name but could not grant $user access" >&2
        fi
    done
    return "$rc"
}

cleanup() {
    local keep_snap=0
    if [ -n "$tmp" ]; then rm -f "$tmp" || true; fi
    if [ -n "$build" ]; then rm -rf "$build" || true; fi
    if [ "$finished" != 1 ]; then
        if [ "$isolate_started" = 1 ]; then
            local name
            for name in "${new_views[@]}"; do
                if dmsetup info "$name" >/dev/null 2>&1; then
                    if ! dmsetup remove "$name" >/dev/null 2>&1; then
                        echo "setup: rollback could not remove the new view $name; stop programs using it" >&2
                    fi
                fi
            done
        fi
        if ! restore_old_views; then
            echo "setup: the old views may not be fully restored" >&2
        fi
        if [ "$publish_started" = 1 ] || [ "$published" = 1 ]; then
            if [ -n "$snap_dir" ] && [ -f "$snap_dir/old.map" ]; then
                if ! mv -f "$snap_dir/old.map" "$2"; then
                    echo "setup: rollback could not restore the old map $2; it is left at $snap_dir/old.map" >&2
                    keep_snap=1
                fi
            else
                if [ -e "$2" ] && ! rm -f "$2"; then
                    echo "setup: rollback could not remove the new map $2" >&2
                fi
            fi
        fi
        if [ -n "$dev_owner" ] && [ -e /dev/bardma ]; then
            if ! chown "$dev_owner" /dev/bardma 2>/dev/null; then
                echo "setup: rollback could not restore /dev/bardma owner $dev_owner" >&2
            fi
        fi
    fi
    if [ -n "$snap_dir" ] && [ "$keep_snap" != 1 ]; then rm -rf "$snap_dir" || true; fi
    return 0
}
trap cleanup EXIT

if ! snap_dir=$(mktemp -d /run/basalt-snap.XXXXXX); then
    echo "setup: cannot make a rollback directory under /run; touching nothing" >&2
    exit 1
fi
if [ -f "$2" ]; then
    oldd=$(drives "$2") || { echo "setup: $2 is not a valid map; touching nothing" >&2; exit 1; }
    if ! cp -a "$2" "$snap_dir/old.map"; then
        echo "setup: cannot back up the old map $2; touching nothing" >&2
        exit 1
    fi
    if ! snapshot_old_views; then
        echo "setup: cannot snapshot the existing views; touching nothing" >&2
        exit 1
    fi
fi
if ! grep -q '^bardma ' /proc/modules; then
    # built for the running kernel in a folder only root writes
    if ! build=$(mktemp -d /run/bardma.XXXXXX); then
        echo "setup: cannot make a build directory under /run; stopped" >&2
        exit 1
    fi
    cp "$here/bardma.c" "$here/Makefile" "$build/"
    flags=; if grep -q CONFIG_CC_IS_CLANG=y "/lib/modules/$(uname -r)/build/.config" 2>/dev/null; then flags=LLVM=1; fi
    make -s -C "$build" KFLAGS="$flags"
    insmod "$build/bardma.ko"
fi
if [ -e /dev/bardma ]; then dev_owner=$(stat -c '%u:%g' /dev/bardma 2>/dev/null || true); fi
if ! tmp=$(mktemp "$2.XXXXXX"); then
    echo "setup: cannot make a temporary map next to $2; stopped" >&2
    exit 1
fi
python3 -I "$here/make_map.py" "$1" "$tmp"
new_names=$(python3 -I -c 'import sys
sys.path.insert(0,sys.argv[1])
import isolate
_,paths,_=isolate.parse(open(sys.argv[2],"rb").read())
print(*isolate.names(sys.argv[3],sys.argv[4],len(paths)))' "$here" "$tmp" "$1" "$user") || {
    echo "setup: cannot name the new views; stopped" >&2
    exit 1
}
read -r -a new_views <<< "$new_names"
if [ "${#new_views[@]}" -eq 0 ]; then
    echo "setup: the new map does not name any read-only views; refusing" >&2
    exit 1
fi
expected=()
for name in "${new_views[@]}"; do expected+=("/dev/mapper/$name"); done
isolate_started=1
python3 -I "$here/isolate.py" "$tmp" "$1" "$user"
got=$(drives "$tmp") || { echo "setup: the new map is not a valid map; stopped" >&2; exit 1; }
if [ "$got" != "${expected[*]}" ]; then
    echo "setup: the new map does not name the expected views; stopped" >&2
    exit 1
fi
for d in "${expected[@]}"; do
    if ! setfacl -m "u:$user:r" "$d"; then
        echo "setup: cannot grant access to the pack's views; stopped" >&2
        exit 1
    fi
done
if ! chown "$user" "$tmp" /dev/bardma; then
    echo "setup: cannot give $user the map and /dev/bardma; stopped" >&2
    exit 1
fi
publish_started=1
mv -f "$tmp" "$2"
tmp= published=1 finished=1
if ! cleanup_stale; then
    echo "setup: the new map is published, but some stale views could not be removed" >&2
fi
for d in $oldd; do
    case "$d" in
        /dev/mapper/basalt-*) ;;
        /dev/*)
            if [ -e "$d" ] && ! setfacl -x "u:$user" "$d" 2>/dev/null; then
                echo "setup: the new map is published, but the old raw ACL on $d could not be removed" >&2
            fi
            ;;
    esac
done
echo "ready: basalt serve ... --low-ram --drive-map $2"
