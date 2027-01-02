#!/usr/bin/env python3
"""Disk-spill restart across undersized write queues against the ample-queue restore control (`--serve`).

    disk_spill_restore_test.py ENGINE MODEL.basalt [ENGINE ARGS...]

Runs 1,024 prompt IDs, generates 32 tokens, sends QUIT so `SessionRuntime::spill_to_disk` writes at exit, then starts a
fresh engine on the same `--conversation-cache-dir` with that full prefix (1,056 IDs) plus 128 new IDs. Restored output
is compared against the ample-queue restore control (`--conversation-cache-disk-queue-mib 256`) rather than a cold
re-prefill, which can round differently across prompt chunks. Exits 77 (SKIP) when the pack does not stream cells.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GEN_FIRST = 32
GEN_FOLLOW = 32


def default_fixtures(model: str) -> Path:
    base = ROOT / "data" / "bench"
    low = Path(model).name.lower()
    if "inkling" in low and (base / "inkling2" / "conv.ids").is_file():
        return base / "inkling2"
    return base


def read_ids(fixtures: Path, name: str, count: int) -> list[int]:
    raw = [int(t) for t in (fixtures / f"{name}.ids").read_text().splitlines()[0].split(",") if t.strip()]
    if not raw:
        raise RuntimeError(f"empty fixture {fixtures / (name + '.ids')}")
    out: list[int] = []
    while len(out) < count:
        out.extend(raw[: count - len(out)])
    return out


class Engine:
    def __init__(self, cmd: list[str], log_path: Path):
        self.log_path = log_path
        self.log = open(log_path, "w", encoding="utf-8")
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1)
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"engine exited before READY (see {log_path})")
            if line.startswith("READY"):
                break

    def gen(self, max_new: int, ids: list[int]) -> tuple[list[int], int]:
        self.p.stdin.write(f"GEN {max_new} temperature=0 {chr(44).join(map(str, ids))}\n")
        self.p.stdin.flush()
        toks: list[int] = []
        reused = 0
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"engine exited unexpectedly (see {self.log_path})")
            f = line.strip().split()
            if not f:
                continue
            if f[0] == "ERR":
                raise RuntimeError(line.strip())
            if f[0] == "REUSED":
                reused = int(f[1])
            elif f[0] == "T":
                toks.append(int(f[1]))
            elif f[0] == "DONE":
                return toks, reused

    def stop(self) -> None:
        try:
            self.p.stdin.write("QUIT\n")
            self.p.stdin.flush()
            self.p.wait(timeout=120)
        except Exception:
            self.p.kill()
        finally:
            self.log.close()


def bcs_files(cache_dir: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(cache_dir.glob("*.bcs"))}


def run_case(engine: str, model: str, extra: list[str], tmp: Path, tag: str, mode: str, queue_mib: int,
             prompt1024: list[int], suffix128: list[int]) -> tuple[list[int], list[int], int, dict[str, bytes], str]:
    cache_dir = tmp / f"cache_{tag}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    common = [
        engine, "--model", model, "--serve",
        "--prompt-cache", "1",
        "--conversation-cache-mib", "0",
        "--conversation-cache-disk-min-tokens", "1",
        "--conversation-cache-disk-mib", "1024",
        "--conversation-cache-disk-queue-mib", str(queue_mib),
        "--conversation-cache-park-mode", mode,
        "--conversation-cache-dir", str(cache_dir),
        "--max-context", "4096",
        "--spec", "0",
        *extra,
    ]
    log1 = tmp / f"{tag}_1.log"
    eng1 = Engine(common, log1)
    try:
        reply32, _ = eng1.gen(GEN_FIRST, prompt1024)
    finally:
        eng1.stop()

    files = bcs_files(cache_dir)
    follow = prompt1024 + reply32 + suffix128
    log2 = tmp / f"{tag}_2.log"
    eng2 = Engine(common, log2)
    try:
        out, reused = eng2.gen(GEN_FOLLOW, follow)
    finally:
        eng2.stop()
    return reply32, out, reused, files, log1.read_text(encoding="utf-8", errors="replace")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine")
    ap.add_argument("model")
    ap.add_argument("--fixtures", default="")
    args, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    fixtures = Path(args.fixtures) if args.fixtures else default_fixtures(args.model)
    prompt1024 = read_ids(fixtures, "conv", 1024)
    suffix128 = read_ids(fixtures, "struct", 128)

    with tempfile.TemporaryDirectory(prefix="basalt_disk_spill_restore_") as tmp_s:
        tmp = Path(tmp_s)
        ctrl_r, ctrl_out, ctrl_reused, ctrl_bcs, _ = run_case(
            args.engine, args.model, extra, tmp, "ctrl_256", "auto", 256, prompt1024, suffix128
        )
        min_ctrl_reused = len(prompt1024) // 2
        if not ctrl_bcs or ctrl_reused < min_ctrl_reused or not ctrl_r or not ctrl_out:
            print(f"disk_spill_restore_test: FAIL (ample-queue control reused={ctrl_reused} "
                  f"[need >={min_ctrl_reused}], files={len(ctrl_bcs)}, "
                  f"first_ids={len(ctrl_r)}, follow_ids={len(ctrl_out)})")
            return 1

        _, auto0_out, auto0_reused, auto0_bcs, _ = run_case(
            args.engine, args.model, extra, tmp, "auto_0", "auto", 0, prompt1024, suffix128
        )
        if not auto0_bcs:
            print("disk_spill_restore_test: SKIP (this model does not stream cells across queue cap 0)")
            return 77

        checks = [("auto queue=0", auto0_out, auto0_reused, auto0_bcs)]
        total_bcs_bytes = sum(len(v) for v in ctrl_bcs.values())
        if total_bcs_bytes > (1 << 20):
            _, auto1_out, auto1_reused, auto1_bcs, _ = run_case(
                args.engine, args.model, extra, tmp, "auto_1", "auto", 1, prompt1024, suffix128
            )
            checks.append(("auto queue=1", auto1_out, auto1_reused, auto1_bcs))

        _, stream0_out, stream0_reused, stream0_bcs, _ = run_case(
            args.engine, args.model, extra, tmp, "stream_0", "stream", 0, prompt1024, suffix128
        )
        checks.append(("stream queue=0", stream0_out, stream0_reused, stream0_bcs))

        _, _, img0_reused, img0_bcs, _ = run_case(
            args.engine, args.model, extra, tmp, "image_0", "image", 0, prompt1024, suffix128
        )

        ok = True
        for label, out, reused, files in checks:
            same_toks = bool(ctrl_out) and out == ctrl_out
            same_bcs = files == ctrl_bcs
            same_reused = reused == ctrl_reused
            print(f"{label}: reused={reused} (ctrl {ctrl_reused}), follow_ids={len(out)}, "
                  f"bcs_equal={same_bcs}, tokens_match={same_toks}")
            if not (same_toks and same_bcs and same_reused):
                ok = False
        img_skipped = len(img0_bcs) == 0 and img0_reused == 0
        print(f"image queue=0: files={len(img0_bcs)}, reused={img0_reused} ({'skipped' if img_skipped else 'UNEXPECTED SAVE'})")
        if not img_skipped:
            ok = False

    if ok:
        print("disk_spill_restore_test: PASS")
        return 0
    print("disk_spill_restore_test: FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
