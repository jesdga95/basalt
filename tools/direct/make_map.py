#!/usr/bin/env python3
"""make_map.py PACK MAP: where each byte range of the pack lies on the raw drives, for --drive-map. Run it as root; it only reads.

The file system names the pack's extents (FIEMAP), and the block devices under it are followed down to whole drives:
partitions, dm-linear and dm-striped. Random pieces are then read both ways and compared. Refused: file systems whose
extents are not places on the device (btrfs, overlay), compressed or encrypted files, md arrays and dm-crypt.
"""
import bisect
import fcntl
import os
import random
import struct
import subprocess
import sys

SECTOR = 512
FIEMAP = 0xC020660B
LAST, MERGED = 0x1, 0x1000
PIECE = 256 << 10   # one read command


def fail(text):
    sys.exit("make_map: " + text)


def extents(fd, size):
    out, at = [], 0
    while at < size:
        n = 512
        buf = bytearray(struct.pack("=QQLLLL", at, size - at, 1, 0, n, 0) + bytes(56 * n))   # 1: sync first
        try:
            fcntl.ioctl(fd, FIEMAP, buf)
        except OSError as e:
            fail(f"the file system does not name this file's extents ({e.strerror})")
        got = struct.unpack_from("=L", buf, 20)[0]
        if got > n:
            fail(f"the file system reported {got} extents for {n} slots")
        if not got:
            fail(f"the pack has a hole at byte {at}")
        for i in range(got):
            logical, physical, length, _, _, flags = struct.unpack_from("=QQQQQL", buf, 32 + 56 * i)
            if flags & ~(LAST | MERGED):
                fail(f"extent flags {flags:#x} at byte {logical}: compressed, encrypted, shared or not written yet")
            if logical != at:
                fail(f"the pack has a hole at byte {at}")
            if not length:
                fail(f"the extent at byte {logical} has no length")
            length = min(length, size - logical)   # ntfs3 ends the last one with the file
            out.append((logical, physical, length))
            at = logical + length
    return out


def check_rows(rows, size):
    """The map covers the pack exactly: contiguous from byte 0, no row past its end."""
    if size <= 0:
        fail("the pack is empty")
    at = 0
    for i, (file, length, d, raw) in enumerate(rows):
        if file != at:
            fail(f"map piece at byte {file} leaves a hole at byte {at}")
        if length <= 0 or file + length > size:
            fail(f"map piece at byte {file} has length {length}, past the pack's {size} bytes")
        if raw % SECTOR:
            fail(f"map piece at byte {file} is not on a sector boundary")
        # Only the pack's last extent may end inside a sector (ntfs3 ends the file there).
        if length % SECTOR and (i != len(rows) - 1 or file + length != size):
            fail(f"map piece at byte {file} ends at {file + length}, inside a sector")
        at = file + length
    if at != size:
        fail(f"the map covers {at} of the pack's {size} bytes")
    if len(rows) > size // SECTOR + 1:
        fail(f"{len(rows)} pieces would exceed the reader's limit of {size // SECTOR + 1}")


def sysfs(dev):
    return os.path.realpath(f"/sys/dev/block/{os.major(dev)}:{os.minor(dev)}")


def read(path):
    with open(path, encoding="ascii") as f:
        return f.read().strip()


def number(text):
    major, minor = map(int, text.split(":"))
    return os.makedev(major, minor)


class Device:
    """Splits a byte range of a block device into (drive, byte, length) pieces."""

    def __init__(self, dev):
        self.dir, self.below = sysfs(dev), []
        self.name = os.path.basename(self.dir)
        if os.path.exists(self.dir + "/partition"):
            self.kind, self.start = "partition", int(read(self.dir + "/start")) * SECTOR
            self.below = [Device(number(read(os.path.dirname(self.dir) + "/dev")))]
        elif os.path.isdir(self.dir + "/dm"):
            self.kind, self.table = "dm", []
            name = read(self.dir + "/dm/name")
            for line in subprocess.check_output(["dmsetup", "table", name], text=True).splitlines():
                start, length, target, *args = line.split()
                if target == "linear":
                    chunk, legs = 0, [args]
                elif target == "striped":
                    chunk, legs = int(args[1]) * SECTOR, [args[2 + 2 * i:4 + 2 * i] for i in range(int(args[0]))]
                else:
                    fail(f"{self.name} is a dm-{target} device: only linear and striped are followed")
                legs = [(Device(number(d)), int(o) * SECTOR) for d, o in legs]
                self.table.append((int(start) * SECTOR, int(length) * SECTOR, chunk, legs))
            self.starts = [t[0] for t in self.table]   # dmsetup lists them in order
        elif os.path.isdir(self.dir + "/md"):
            fail(f"{self.name} is an md array: only partitions, dm-linear and dm-striped are followed")
        else:
            self.kind = "drive"

    def pieces(self, at, length):
        if self.kind == "drive":
            yield self.name, at, length
        elif self.kind == "partition":
            yield from self.below[0].pieces(self.start + at, length)
        else:
            while length > 0:
                start, size, chunk, legs = self.table[bisect.bisect_right(self.starts, at) - 1]
                offset = at - start
                n = min(length, size - offset)
                if chunk:
                    stripe, inside = divmod(offset, chunk)
                    n = min(n, chunk - inside)
                    leg, base = legs[stripe % len(legs)]
                    offset = stripe // len(legs) * chunk + inside
                else:
                    leg, base = legs[0]
                yield from leg.pieces(base + offset, n)
                at += n
                length -= n


def commands(pieces):
    for name, at, length in pieces:
        for o in range(0, length, PIECE):
            yield name, at + o, min(PIECE, length - o)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    pack, out = sys.argv[1:]
    fd = os.open(pack, os.O_RDONLY)
    info = os.fstat(fd)
    if not os.path.exists(f"/sys/dev/block/{os.major(info.st_dev)}:{os.minor(info.st_dev)}"):
        fail("this file system has no block device of its own (btrfs, overlay, network): use ext4, xfs or ntfs3")
    if subprocess.check_output(["stat", "-f", "-c", "%T", pack], text=True).strip() == "btrfs":
        fail("btrfs extents are not places on the drive: put the pack on ext4, xfs or ntfs3")
    top, drives, rows = Device(info.st_dev), [], []
    for logical, physical, length in extents(fd, info.st_size):
        for name, at, n in commands(top.pieces(physical, length)):
            if name not in drives:
                drives.append(name)
            d = drives.index(name)
            if rows and rows[-1][2] == d and rows[-1][0] + rows[-1][1] == logical and rows[-1][3] + rows[-1][1] == at and rows[-1][1] + n <= PIECE:
                rows[-1][1] += n
            else:
                rows.append([logical, n, d, at])
            logical += n
    if len(drives) > 8:
        fail(f"{len(drives)} drives: at most 8")
    check_rows(rows, info.st_size)
    raw, pick = [os.open("/dev/" + d, os.O_RDONLY) for d in drives], random.Random(1)
    for file, n, d, at in rows:
        if at + n > os.lseek(raw[d], 0, os.SEEK_END):
            fail(f"map piece at byte {file} lies past the end of {drives[d]}")
    for file, n, d, at in pick.sample(rows, min(300, len(rows))):
        if os.pread(raw[d], n, at) != os.pread(fd, n, file):
            fail(f"the drive's bytes at {drives[d]}:{at} are not the pack's at {file}")
    with open(out, "wb") as f:
        f.write(struct.pack("<8sQQQ", b"PUMICE01", len(rows), info.st_size, len(drives)))
        for d in drives:
            f.write(("/dev/" + d).encode().ljust(64, b"\0"))
        f.write(b"".join(struct.pack("<QQQQ", *r) for r in rows))
    print(f"map: {len(rows)} pieces on {', '.join(drives)}; {min(300, len(rows))} random ones compared, all equal")


if __name__ == "__main__":
    main()
