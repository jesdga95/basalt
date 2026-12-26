#!/usr/bin/env python3
"""isolate.py MAP PACK USER: setup.sh helper; put the map's extents on read-only views.

Read access to a raw drive exposes every file on it. Setup instead creates one read-only dm-linear view per
drive, holding only the sectors of that drive the pack's extents occupy, and rewrites the map to name the views.
The views are named from the pack and user, so setup can replace its own stale ones and off can remove them.
The map keeps its file byte ranges and piece lengths; only each piece's drive offset becomes its view offset.
Refused: an inconsistent map, overlaps, unknown drives, or a view that dmsetup cannot make.
"""
import hashlib
import os
import re
import stat
import struct
import subprocess
import sys
import tempfile
import time

SECTOR = 512
MAGIC = b"PUMICE01"


def fail(text):
    sys.exit("setup: " + text)


def device_bytes(path):
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError as e:
        fail(f"cannot open {path}: {e.strerror}")
    try:
        if not stat.S_ISBLK(os.fstat(fd).st_mode):
            fail(f"{path} is not a block device")
        return os.lseek(fd, 0, os.SEEK_END)
    except OSError as e:
        fail(f"cannot read the size of {path}: {e.strerror}")
    finally:
        os.close(fd)


def path_kind(path):
    """Return "view", "raw", or None for a path a map may name."""
    if re.fullmatch(r"/dev/mapper/basalt-[0-9a-f]{16}-[0-7]", path):
        return "view"
    if re.fullmatch(r"/dev/[A-Za-z0-9._-]+", path) and path not in ("/dev/.", "/dev/.."):
        return "raw"
    return None


def parse(data):
    if len(data) < 32 or data[:8] != MAGIC:
        fail("the map is not a PUMICE01 map")
    pieces, size, ndrives = struct.unpack_from("<QQQ", data, 8)
    if not 1 <= ndrives <= 8 or len(data) != 32 + 64 * ndrives + 32 * pieces:
        fail("the map's size does not match its piece and drive counts")
    paths = []
    for i in range(ndrives):
        row = data[32 + 64 * i: 96 + 64 * i]
        nul = row.find(b"\0")
        if nul < 1:
            fail(f"the map's drive path {i} is empty or not terminated")
        if any(row[nul + 1:]):
            fail(f"the map's drive path {i} has bytes after its terminator")
        raw = row[:nul]
        if any(c < 0x20 or c > 0x7e for c in raw):
            fail(f"the map's drive path {i} has non-printable bytes")
        path = raw.decode("ascii")
        if path_kind(path) is None:
            fail(f"the map's drive path {path!r} is not a raw /dev/ drive or a basalt read-only view")
        paths.append(path)
    rows = []
    base = 32 + 64 * ndrives
    for i in range(pieces):
        file, length, d, raw = struct.unpack_from("<QQQQ", data, base + 32 * i)
        rows.append([file, length, d, raw])
    return size, paths, rows


def check(rows, size, paths):
    if size <= 0:
        fail("the pack is empty")
    if not 1 <= len(paths) <= 8:
        fail("the map must name 1 to 8 drives")
    if len(rows) > size // SECTOR + 1:
        fail(f"{len(rows)} pieces would exceed the reader's limit of {size // SECTOR + 1}")
    at, used = 0, set()
    for i, (file, length, d, raw) in enumerate(rows):
        if file != at:
            fail(f"map piece at byte {file} leaves a hole at byte {at}")
        if length <= 0 or file + length > size:
            fail(f"map piece at byte {file} has length {length}, past the pack's {size} bytes")
        if d >= len(paths):
            fail(f"map piece at byte {file} names drive {d}, beyond the map's {len(paths)}")
        if raw % SECTOR:
            fail(f"map piece at byte {file} is not on a sector boundary")
        if length % SECTOR and (i != len(rows) - 1 or file + length != size):
            fail(f"map piece at byte {file} ends at {file + length}, inside a sector")
        at, used = file + length, used | {d}
    if at != size:
        fail(f"the map covers {at} of the pack's {size} bytes")
    if used != set(range(len(paths))):
        fail("the map names a drive that no piece uses")


def plan(rows, paths, sizes):
    """Return (intervals per drive, each row's view offset); every interval is exact bytes, sectors rounded up."""
    if not 1 <= len(paths) <= 8:
        fail("the map must name 1 to 8 drives")
    by_drive = [[] for _ in paths]
    row_iv = [None] * len(rows)
    for i, (file, length, d, raw) in enumerate(rows):
        ivs = by_drive[d]
        if ivs and ivs[-1]["len"] % SECTOR == 0 and ivs[-1]["raw"] + ivs[-1]["len"] == raw:
            iv = ivs[-1]
            iv["len"] += length
        else:
            iv = {"raw": raw, "len": length}
            ivs.append(iv)
        row_iv[i] = iv
    views = []
    for d, ivs in enumerate(by_drive):
        pos = 0
        for iv in ivs:
            iv["view"] = pos
            iv["sectors"] = (iv["len"] + SECTOR - 1) // SECTOR
            pos += iv["sectors"]
        views.append((pos, ivs))
        end = max((iv["raw"] + iv["len"] for iv in ivs), default=0)
        if end > sizes[d] or max((iv["raw"] // SECTOR + iv["sectors"] for iv in ivs), default=0) * SECTOR > sizes[d]:
            fail(f"the map's extents lie past the end of {paths[d]}")
        ordered = sorted(ivs, key=lambda iv: iv["raw"])
        for before, after in zip(ordered, ordered[1:]):
            if before["raw"] + before["len"] > after["raw"]:
                fail(f"the map's extents overlap on {paths[d]}")
    offsets = [iv["view"] * SECTOR + (rows[i][3] - iv["raw"]) for i, iv in enumerate(row_iv)]
    return views, offsets


def tables(paths, views):
    out = []
    for path, (_, ivs) in zip(paths, views):
        out.append("".join(f"{iv['view']} {iv['sectors']} linear {path} {iv['raw'] // SECTOR}\n" for iv in ivs))
    return out


def names(pack, user, count):
    tag = hashlib.sha256((os.path.realpath(pack) + "\0" + user).encode()).hexdigest()[:16]
    return [f"basalt-{tag}-{i}" for i in range(count)]


def run(argv, **kw):
    kw.setdefault("stdout", subprocess.DEVNULL)
    try:
        return subprocess.run(argv, stderr=subprocess.PIPE, text=True, **kw)
    except OSError as e:
        fail(f"cannot run {argv[0]}: {e.strerror}")


def remove(name):
    res = run(["dmsetup", "remove", name])
    if res.returncode:
        print(f"setup: could not remove view {name}", file=sys.stderr)
        return False
    return True


def view_table(name):
    res = run(["dmsetup", "table", name], stdout=subprocess.PIPE)
    if res.returncode:
        fail(f"cannot read the table of the existing view {name}: {res.stderr.strip()}")
    table = (res.stdout or "").strip()
    if not table:
        fail(f"the existing view {name} has an empty table")
    return table + "\n"


def wait_view(name, path):
    def ready():
        try:
            return os.path.exists(path) and stat.S_ISBLK(os.stat(path).st_mode)
        except OSError:
            return False

    for _ in range(30):
        if ready():
            return True
        time.sleep(0.1)
    run(["dmsetup", "mknodes", name])
    for _ in range(20):
        if ready():
            return True
        time.sleep(0.1)
    return False


def restore_view(name, table, path):
    """Put an old view back after a failed replacement; best effort, reporting what it could not restore."""
    if run(["dmsetup", "info", name]).returncode == 0:
        if not remove(name):
            print(f"setup: rollback could not remove view {name} to restore it", file=sys.stderr)
            return False
    res = run(["dmsetup", "create", name, "--readonly", "--addnodeoncreate"], input=table)
    if res.returncode:
        print(f"setup: rollback could not recreate old view {name}: {res.stderr.strip()}", file=sys.stderr)
        return False
    if not wait_view(name, path):
        print(f"setup: rollback recreated {name}, but its node did not appear at {path}", file=sys.stderr)
        return False
    return True


def apply(map_path, pack, user):
    with open(map_path, "rb") as f:
        data = f.read()
    size, paths, rows = parse(data)
    if any(path_kind(p) != "raw" for p in paths):
        fail("the map already names read-only views; isolate needs a map of raw drives")
    check(rows, size, paths)
    views, offsets = plan(rows, paths, [device_bytes(p) for p in paths])
    count = len(paths)
    view_names = names(pack, user, count)
    view_paths = [f"/dev/mapper/{n}" for n in view_names]
    if any(len(p.encode()) > 63 for p in view_paths):
        fail("a view path is longer than the map's 63-byte drive paths")
    created = []
    replaced = []
    tmp = None
    done = False
    try:
        for name, table, view_path, (sectors, _) in zip(view_names, tables(paths, views), view_paths, views):
            existing = run(["dmsetup", "info", name]).returncode == 0
            old_table = None
            if existing:
                old_table = view_table(name)
                gone = run(["dmsetup", "remove", name]).returncode == 0
                if not gone or run(["dmsetup", "info", name]).returncode == 0:
                    fail(f"the view {name} is in use or cannot be removed; stop programs using the old map")
                replaced.append((name, old_table))
            res = run(["dmsetup", "create", name, "--readonly", "--addnodeoncreate"], input=table)
            if res.returncode:
                fail(f"cannot make the read-only view {name}: {res.stderr.strip()}")
            created.append(name)
            if not wait_view(name, view_path):
                fail(f"the view {name} did not appear at {view_path}")
            if device_bytes(view_path) != sectors * SECTOR:
                fail(f"the view {name} is not the size of the pack's extents on {view_path}")
        out = bytearray(MAGIC)
        out += struct.pack("<QQQ", len(rows), size, count)
        for p in view_paths:
            out += p.encode("ascii").ljust(64, b"\0")
        for i, (file, length, d, _) in enumerate(rows):
            out += struct.pack("<QQQQ", file, length, d, offsets[i])
        directory = os.path.dirname(os.path.abspath(map_path))
        fd, tmp = tempfile.mkstemp(prefix=os.path.basename(map_path) + ".new.", dir=directory)
        with os.fdopen(fd, "wb") as f:
            f.write(out)
        os.replace(tmp, map_path)
        tmp = None
        done = True
    finally:
        if not done:
            if tmp is not None:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
            for name in reversed(created):
                remove(name)
            for name, old_table in reversed(replaced):
                restore_view(name, old_table, f"/dev/mapper/{name}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        fail("usage: isolate.py MAP PACK USER")
    apply(sys.argv[1], sys.argv[2], sys.argv[3])
