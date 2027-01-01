"""Do requests decoded together give the tokens they give alone, and how fast are they together?

    python3 tools/batch_identity.py ENGINE --model FILE.basalt [--slots 2,4,8] [--tokens N] [--fixtures DIR]
                                    [--check-logprobs] [--out FILE.json] [-- ENGINE ARGS...]

The serve-level batch check of any model (docs/architecture/batching.md). First each prompt (the bench fixtures conv, struct,
prose) runs in an engine of one slot: the reference. Then for each slot count N the engine runs N slots (`--max-running N`): each of N prompts (the fixtures in turn) runs alone in slot 0, then
all N run together, one per slot, at temperature 0. Every slot's tokens, alone and together, must equal the reference.

Prints per slot count the aggregate tokens per second of the together run (every slot's tokens over the wall time from the
first request to the last one's end), the experts the engine put in RAM, and IDENTICAL or DIFFERS per slot; `--out` keeps
every token, so two builds' runs can be compared. Exit 1 when any slot differs, 2 when the engine fails or a
slot reports an unsuccessful finish, no tokens or an inconsistent token count. --check-logprobs also compares the
chosen tokens' log probabilities at the precision printed by the engine. The extra readback affects the timing.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Protocol

HERE = Path(__file__).resolve().parent
PROMPTS = ("conv", "struct", "prose")


def fixture_ids(fixtures: Path, name: str) -> str:
    # A prefill fixture has three lines (before, body, after) forming one prompt.
    text = (fixtures / f"{name}.ids").read_text()
    return ",".join(text.replace(",", " ").split())


class Engine:
    def __init__(self, cmd: list[str], log: Path):
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(log, "w"), text=True, bufsize=1)
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"the engine exited before READY (see {log})")
            if line.startswith("READY"):
                break

    def send(self, line: str) -> None:
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def read(self) -> str:
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("the engine exited")
        return line.rstrip("\n")

    def stop(self) -> None:
        try:
            self.send("QUIT")
            self.p.wait(timeout=60)
        except Exception:
            self.p.kill()


def ram_experts(log: Path) -> int | None:
    """The experts the engine's start put in RAM: its "experts: N of M in RAM" line, or the expert tier's "expert homes of
    N per layer: ... RAM R" line (R, a layer's). Rounded GiB alone cannot give an expert count."""
    text = log.read_text(errors="replace")
    m = re.search(r"experts: (\d+) of \d+ in RAM", text)
    if m:
        return int(m.group(1))
    m = re.search(r"expert homes of \d+ per layer: .*?RAM (\d+)", text)
    return int(m.group(1)) if m else None


class SlotEngine(Protocol):
    def send(self, line: str, /) -> None: ...
    def read(self) -> str: ...


def run_slots(eng: SlotEngine, jobs: list[tuple[int, str]], max_new: int, *,
              logprobs: dict[int, list[float]] | None = None,
              require_overlap: bool = False) -> tuple[dict[int, list[int]], float]:
    """Starts every (slot, ids) request, one BGEN after the other as each is admitted, and reads until all are done: each
    slot's tokens and the wall time. A request the KV pool has no room for (BWAIT) asks again after the next BDONE, as the
    server does. With require_overlap, announce the following admissions and require a BT from every slot while
    all the jobs are live. A serialized run cannot establish batch parity."""
    toks: dict[int, list[int]] = {b: [] for b, _ in jobs}
    if not jobs or len(toks) != len(jobs) or max_new < 1:
        raise RuntimeError("expected distinct slots and a positive token limit")
    scores: dict[int, list[tuple[int, float]]] = {b: [] for b in toks}
    live: set[int] = set()
    overlapping: set[int] = set()
    waiting: list[tuple[int, str]] = []
    t0 = time.monotonic()

    def handle(line: str, admitting: int) -> str | None:
        f = line.split()
        if not f:
            return None
        if logprobs is not None and f[0] in ("P", "BP"):
            # All BP rows of a speculative window arrive before its one BT line.
            i = 1 if f[0] == "P" else 2
            try:
                b = admitting if i == 1 else int(f[1])
                token, lp = int(f[i]), float(f[i + 1])
            except (IndexError, ValueError):
                raise RuntimeError(f"invalid logprob: {line}") from None
            if b not in toks or (i == 2 and b not in live) or not math.isfinite(lp) or lp == -9999:
                raise RuntimeError(f"unexpected or unavailable logprob: {line}")
            scores[b].append((token, lp))
        elif f[0] == "T":
            if admitting < 0 or len(f) != 2 or not f[1].isdecimal():
                raise RuntimeError(f"unexpected admission token: {line}")
            toks[admitting].append(int(f[1]))
        elif f[0] == "BT":
            if len(f) < 3 or not f[1].isdecimal() or int(f[1]) not in live or not all(x.isdecimal() for x in f[2:]):
                raise RuntimeError(f"unexpected slot tokens: {line}")
            toks[int(f[1])].extend(int(x) for x in f[2:])
            if require_overlap and len(live) == len(jobs):
                overlapping.add(int(f[1]))
        elif f[0] == "DONE" and admitting >= 0:
            # Admission has its own count (zero when the first pick is deferred to a batch window).
            if len(f) < 6 or f[5] not in ("length", "stop") or f[1] != str(len(toks[admitting])):
                raise RuntimeError(f"failed admission for slot {admitting}: {line}")
        elif f[0] == "BDONE":
            # BDONE includes any token sent during admission. Matching prefixes alone do not prove success.
            if len(f) < 4 or not f[1].isdecimal() or int(f[1]) not in live:
                raise RuntimeError(f"unexpected slot completion: {line}")
            b = int(f[1])
            if f[3] not in ("length", "stop") or f[2] != str(len(toks[b])) or not 0 < len(toks[b]) <= max_new:
                raise RuntimeError(f"slot {b} received {len(toks[b])} tokens: {line}")
            live.remove(b)
            return "done"
        elif f[0] == "BADM":
            if (len(f) < 3 or admitting < 0 or f[1] != str(admitting) or f[2] not in ("0", "1", "2")
                    or len(toks[admitting]) != (0 if f[2] == "2" else 1)):
                raise RuntimeError(f"invalid admission for slot {admitting}: {line}")
            if f[2] != "0":
                live.add(admitting)
            return "admitted"
        elif f[0] == "BWAIT":
            if admitting < 0 or len(f) < 2 or f[1] != str(admitting) or toks[admitting]:
                raise RuntimeError(f"unexpected wait: {line}")
            return "wait"
        elif f[0] == "ERR":
            raise RuntimeError(line)
        return None

    def admit(b: int, ids: str, more: bool = False) -> int:
        """BGEN, then lines until its answer; the BDONE lines read meanwhile."""
        key = " logprobs=0" if logprobs is not None else ""
        if more:
            key += " more=1"
        eng.send(f"BGEN {b} {max_new}{key} {ids}")
        ends = 0
        while True:
            r = handle(eng.read(), b)
            if r == "done":
                ends += 1
            elif r == "admitted":
                return ends
            elif r == "wait":
                waiting.append((b, ids))
                return ends

    for i, (b, ids) in enumerate(jobs):
        admit(b, ids, require_overlap and i + 1 < len(jobs))
    while live or waiting:
        if not live:
            raise RuntimeError(f"slot {waiting[0][0]} waits for room with nothing running")
        ends = 1 if handle(eng.read(), -1) == "done" else 0
        while ends and waiting:
            ends -= 1
            ends += admit(*waiting.pop(0))
    wall = time.monotonic() - t0
    if require_overlap and len(overlapping) != len(jobs):
        raise RuntimeError(f"no overlapping output from slots {sorted(toks.keys() - overlapping)}")
    if logprobs is not None:
        for b, rows in scores.items():
            if [token for token, _ in rows] != toks[b]:
                raise RuntimeError(f"slot {b}: logprob rows do not match emitted tokens")
            logprobs[b] = [lp for _, lp in rows]
    return toks, wall


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine")
    ap.add_argument("--model", required=True)
    ap.add_argument("--slots", default="2,4,8")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--fixtures", default="")
    ap.add_argument("--prompt-tokens", type=int, default=0,
                    help="each fixture's first N tokens only (0: all of it): a short prompt takes the windowed read")
    ap.add_argument("--check-logprobs", action="store_true", help="require identical chosen-token logprobs as well as IDs")
    ap.add_argument("--out", default="")
    ap.add_argument("--log-dir", default=".")
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    a = ap.parse_args(argv[:cut])
    extra = argv[cut + 1:]
    if not re.fullmatch(r"[1-9][0-9]*(,[1-9][0-9]*)*", a.slots) or a.tokens < 1:
        ap.error("--slots and --tokens must be positive")
    fixtures = Path(a.fixtures) if a.fixtures else HERE.parent / "data" / "bench"

    def prompt_ids(name: str) -> str:
        ids = fixture_ids(fixtures, name)
        return ",".join(ids.split(",")[:a.prompt_tokens]) if a.prompt_tokens > 0 else ids
    def one(eng, ids):
        scores = {} if a.check_logprobs else None
        tokens, _ = run_slots(eng, [(0, ids)], a.tokens, logprobs=scores)
        return tokens[0], scores[0] if scores is not None else None

    flag = "--max-running"
    report: dict = {"slots": {}}
    differs = False
    # the reference: each prompt in an engine of one slot
    log = Path(a.log_dir) / "batch_identity.ref.log"
    try:
        eng = Engine([a.engine, "--model", a.model, "--serve", flag, "1", "--prompt-cache", "0"] + extra, log)
        try:
            ref = {name: one(eng, prompt_ids(name)) for name in PROMPTS}
        finally:
            eng.stop()
    except RuntimeError as e:
        print(f"one slot: {e} (see {log})")
        return 2
    report["reference"] = {name: row[0] for name, row in ref.items()}
    if a.check_logprobs:
        report["reference_logprobs"] = {name: row[1] for name, row in ref.items()}
    for n in [int(s) for s in a.slots.split(",")]:
        ids = [prompt_ids(PROMPTS[j % len(PROMPTS)]) for j in range(n)]
        log = Path(a.log_dir) / f"batch_identity.{n}.log"
        cmd = [a.engine, "--model", a.model, "--serve", flag, str(max(n, 2)), "--prompt-cache", "0"] + extra
        try:
            eng = Engine(cmd, log)
        except RuntimeError as e:
            print(e)
            return 2
        try:
            alone = [one(eng, prompt) for prompt in ids]
            scores = {} if a.check_logprobs else None
            together, wall = run_slots(eng, list(enumerate(ids)), a.tokens, logprobs=scores)
        except RuntimeError as e:
            print(f"{n} slots: {e} (see {log})")
            return 2
        finally:
            eng.stop()
        total = sum(len(t) for t in together.values())
        same = [(together[b], scores[b] if scores is not None else None) == alone[b] == ref[PROMPTS[b % len(PROMPTS)]]
                for b in range(n)]
        differs |= not all(same)
        rate = total / wall if wall > 0 else 0.0
        ram = ram_experts(log)
        placement = f"{ram} experts in RAM" if ram is not None else "RAM expert count unknown"
        print(f"{n} slots: {total} tokens in {wall:.2f} s = {rate:.1f} tok/s together, {placement}; " +
              ", ".join(f"slot {b} {PROMPTS[b % len(PROMPTS)]} {'IDENTICAL' if s else 'DIFFERS'}" for b, s in enumerate(same)))
        report["slots"][str(n)] = {"tok_s": rate, "tokens": total, "wall_s": wall, "ram_experts": ram,
                                   "alone": [row[0] for row in alone], "together": [together[b] for b in range(n)]}
        if scores is not None:
            report["slots"][str(n)].update(alone_logprobs=[row[1] for row in alone],
                                           together_logprobs=[scores[b] for b in range(n)])
    if a.out:
        Path(a.out).write_text(json.dumps(report))
    print("BATCH IDENTICAL" if not differs else "BATCH DIFFERS")
    return 1 if differs else 0


if __name__ == "__main__":
    sys.exit(main())
