#!/usr/bin/env python3
"""DeepSeek-V4.1 keeps prompt positions absolute through text, image and trailing text.

    deepseek_image_progress_test.py ENGINE MODEL.basalt [ENGINE ARGS...]

Requires a GPU and a vision pack. Check the raw PP and PL records before the HTTP server sees them.
"""
from __future__ import annotations

import argparse
import shutil
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path
from typing import TextIO

IMAGE_PAD = 9
PREFIX = 256


def picture() -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    header = struct.pack(">2I5B", 224, 224, 8, 2, 0, 0, 0)
    pixels = (b"\x00" + b"\x20\x80\xe0" * 224) * 224
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(pixels))
            + chunk(b"IEND", b""))


def read_until(stream: TextIO, tag: str) -> list[list[str]]:
    records = []
    for line in stream:
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "ERR" or fields[:2] == ["ENC", "ERR"]:
            raise RuntimeError(line.strip())
        records.append(fields)
        if fields[0] == tag:
            return records
    raise RuntimeError(f"engine exited before {tag}")


def check(records: list[list[str]], image_end: int, total: int) -> None:
    last = live = 0
    tokens = []
    committed = []
    resume = reused = -1
    for f in records:
        if f[0] == "RESUME":
            resume = int(f[1])
        elif f[0] in ("PP", "PL"):
            # PL is throttled. Check every tick that arrived against both kinds of progress.
            pos = int(f[1])
            if resume != 0 or reused != -1 or int(f[2]) != total or not last <= pos < total:
                raise RuntimeError(f"bad progress after {last}/{total} (image {PREFIX}..{image_end}): {' '.join(f)}")
            last = pos
            if f[0] == "PP":
                committed.append(pos)
            else:
                live += 1
        elif f[0] == "REUSED":
            reused = int(f[1])
        elif f[0] == "T":
            tokens.append(int(f[1]))
    # The first decode window consumes the final prompt token.
    if not {PREFIX, image_end, total - 1}.issubset(committed):
        raise RuntimeError(f"missing text/image boundaries for {PREFIX}, {image_end}, {total - 1}: PP {committed}")
    done = records[-1]
    if (reused != 0 or len(tokens) != 1 or int(done[1]) != len(tokens) or int(done[2]) != total
            or done[5] not in ("length", "stop") or int(done[8]) != reused or int(done[14]) != total):
        raise RuntimeError(f"expected a fresh {total}-token prompt and one reply token: REUSED {reused}, T {tokens}, {done}")
    print(f"prompt {total}, image {PREFIX}..{image_end}, PP {committed}, {live} PL records, token {tokens[0]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine")
    ap.add_argument("model", type=Path)
    args, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    exe = Path(shutil.which(args.engine) or args.engine).resolve()
    cmd = [str(exe), "--model", str(args.model.resolve()), "--serve", "--vision", "--image-pad-id", str(IMAGE_PAD),
           "--max-running", "1", "--max-context", "4096", "--spec", "0", "--prompt-cache", "0", *extra]
    # ENC takes whitespace-delimited paths, so keep its filenames relative even when the temp directory has spaces.
    with tempfile.TemporaryDirectory(prefix="basalt_image_progress_") as tmp:
        (Path(tmp) / "image.png").write_bytes(picture())
        with subprocess.Popen(cmd, cwd=tmp, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1) as proc:
            read_until(proc.stdout, "READY")
            print("ENC image.png image.sve", file=proc.stdin, flush=True)
            enc = read_until(proc.stdout, "ENC")[-1]
            # A local image row count must be smaller than the preceding text, even if no live tick fires.
            if enc[1] != "OK" or not 0 < int(enc[2]) < PREFIX:
                raise RuntimeError(f"unexpected encoding: {enc}")
            rows = int(enc[2])
            ids = [42] * PREFIX + [IMAGE_PAD] * rows + [43, 44]
            print("GENI 1 temperature=0 image.sve " + ",".join(map(str, ids)), file=proc.stdin, flush=True)
            records = read_until(proc.stdout, "DONE")
            proc.communicate("QUIT\n")
            if proc.returncode:
                raise RuntimeError(f"engine exited with code {proc.returncode}")
    check(records, PREFIX + rows, len(ids))
    print("deepseek_image_progress_test: PASS")


if __name__ == "__main__":
    main()
