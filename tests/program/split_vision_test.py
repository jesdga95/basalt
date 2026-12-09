#!/usr/bin/env python3
"""Images on a layer split run the encoder inside the engine (`--vision dynamic`).

    split_vision_test.py ENGINE MODEL.basalt [-- ENGINE ARGS...]

A previous build refused the in-engine encoder whenever `gpu-mode split` had a second stage ("the in-engine image
encoder needs one GPU's expert cache with a prompt lend region"): the encode lent the main card's expert-cache slots
but the guard also looked at the later stages' caches. This test starts a split engine with vision on, sends one
`ENC` between requests, and checks that the encoder answers `OK` and that the split stage still decodes a text prompt
afterwards (the lent slots came back). It also sends a `GENI` whose embeddings file is that encode's, so the picture's
rows go through the split prompt path, and checks the reply decodes to text.

The engine is driven over its stdin protocol; it needs two sm_120 cards. Exits 77 when the pack is missing or fewer
than two GPUs are present.
"""
from __future__ import annotations

import argparse
import json
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import model_file  # noqa: E402
import tokenizer as ST  # noqa: E402

IMAGE_PAD = "<|image_pad|>"
VISION_START = "<|vision_start|>"
VISION_END = "<|vision_end|>"


def png_solid(w: int, h: int, rgb: tuple[int, int, int]) -> bytes:
    """A w x h RGB PNG, one colour: small and deterministic, decoded by the engine's own decoder."""
    row = b"\x00" + bytes(rgb) * w
    raw = row * h

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


class Engine:
    def __init__(self, cmd: list[str], log_path: Path, model: str):
        self.log = open(log_path, "w")
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                                  text=True, bufsize=1)
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"engine exited before READY (see {log_path})")
            if line.startswith("READY"):
                break
        mf = model_file.ModelFile(model)
        vocab = json.loads(mf.read("tokenizer/vocab.json"))
        tokens: list[str | None] = [None] * len(vocab)
        for t, i in vocab.items():
            tokens[i] = t
        merges = mf.read("tokenizer/merges.txt").decode().split("\n")
        types = json.loads(mf.read("tokenizer/token_type.json"))
        self.tok = ST.Tokenizer(tokens, merges, types)

    def send(self, line: str) -> None:
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def read(self) -> str:
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("engine exited unexpectedly")
        line = line.rstrip("\n")
        if line.startswith("ERR"):
            raise RuntimeError(line)
        return line

    def enc(self, image: Path, out: Path) -> tuple[int, int, int]:
        """One ENC: the image token count and the grid the encoder reports (`ENC OK <n> <nx> <ny> <ms>`)."""
        self.send(f"ENC {image} {out}")
        f = self.read().split()
        if len(f) < 5 or f[0] != "ENC" or f[1] != "OK":
            raise RuntimeError("ENC did not answer OK: " + " ".join(f))
        return int(f[2]), int(f[3]), int(f[4])

    def gent(self, text: str, max_new: int = 16) -> tuple[int, list[int]]:
        payload = text.encode("utf-8")
        self.send(f"GENT {max_new} temperature=0 {len(payload)}")
        self.p.stdin.write(text)
        self.p.stdin.flush()
        ids: list[int] = []
        reused = -1
        while True:
            f = self.read().split()
            if f[0] == "REUSED":
                reused = int(f[1])
            elif f[0] == "T":
                ids.append(int(f[1]))
            elif f[0] == "DONE":
                return reused, ids

    def geni(self, text: str, emb: Path, max_new: int = 16) -> list[int]:
        ids = self.tok.encode(text, parse_special=True)
        self.send(f"GENI {max_new} temperature=0 {emb} " + ",".join(map(str, ids)))
        out: list[int] = []
        while True:
            f = self.read().split()
            if f[0] == "T":
                out.append(int(f[1]))
            elif f[0] == "DONE":
                return out

    def text(self, ids: list[int]) -> str:
        return self.tok.decode(ids).strip()

    def stop(self) -> None:
        try:
            self.send("QUIT")
            self.p.wait(timeout=60)
        except Exception:
            self.p.kill()
        finally:
            self.log.close()


def gpu_count() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30)
        return len([l for l in out.stdout.splitlines() if l.strip()])
    except Exception:
        return 0


def cmd(args, extra: list[str]) -> list[str]:
    return [args.engine, "--model", args.model, "--serve", "--gpu", "0,1", "--gpu-mode", "split",
            "--gpu-share", "1,1", "--kv", "int8", "--max-context", "8192", "--max-running", "1",
            "--prompt-cache", "1", "--vision", *extra]


def self_pad(eng: Engine) -> int:
    """The image pad token's id, read from the pack's vocabulary (the engine's own token names)."""
    return eng.tok.ids[IMAGE_PAD]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine")
    ap.add_argument("model")
    args, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    if not Path(args.model).is_file():
        print("split_vision_test: skip: no model pack")
        return 77
    if gpu_count() < 2:
        print("split_vision_test: skip: fewer than two GPUs")
        return 77

    with tempfile.TemporaryDirectory(prefix="basalt_split_vision_") as tmp:
        tmp = Path(tmp)
        image = tmp / "image.png"
        image.write_bytes(png_solid(512, 512, (40, 120, 200)))
        emb = tmp / "image.sve"
        eng = Engine(cmd(args, extra), tmp / "engine.log", args.model)
        try:
            n, nx, ny = eng.enc(image, emb)
            if n <= 0 or nx <= 0 or ny <= 0 or nx * ny != n:
                print(f"FAIL: ENC answered an odd grid: n={n} nx={nx} ny={ny}")
                return 1
            print(f"ENC OK: {n} rows in a {nx}x{ny} grid ({emb.stat().st_size} bytes)")

            # a text prompt still decodes through the split after the encode (the lent slots came back)
            reused, ids = eng.gent("Reply with exactly: OK", 32)
            answer = eng.text(ids)
            if not answer:
                print("FAIL: the split engine gave no text after the encode")
                return 1
            print(f"text after ENC: {answer!r} reused={reused}")

            # the picture's rows through the split prompt path: the pads at the vision markers get its rows
            pad = self_pad(eng)
            pads = ",".join([str(pad)] * n)
            prompt = f"{VISION_START}{pads}{VISION_END}\nDescribe the colour in one word."
            media = eng.geni(prompt, emb, 24)
            caption = eng.text(media)
            if not caption:
                print("FAIL: GENI gave no text")
                return 1
            print(f"GENI caption: {caption!r}")
        finally:
            eng.stop()
    print("split_vision_test: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
