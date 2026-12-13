"""Qualify long prompt reuse through the production Python scheduler and a model pack.

    python3 tests/program/session_prefix_gpu.py ENGINE PACK [-- ENGINE_ARGS...]

The report, request metrics, complete protocol transcript and engine logs remain in the printed output directory.
Tokens and the emitted top-five log probabilities must agree exactly. The existing protocol rounds probabilities
to six decimal places; this check does not substitute for a direct comparison of native floating-point buffers.
"""
from __future__ import annotations

import hashlib
import json
import math
import queue
import struct
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from serve.api.logprobs import REQUEST_KEY  # noqa: E402
from serve.engine.process import ProcessEngine, WakeEvent  # noqa: E402
from tools.batch_identity import fixture_ids  # noqa: E402
from tools.greedy_identity import set_args  # noqa: E402
from tools.model_file import ModelFile  # noqa: E402

SLOTS, PROMPT_TOKENS, OUTPUT_TOKENS = 6, 97171, 32
BASE = ["--max-running", str(SLOTS), "--spec", "5", "--kv", "int8", "--max-context", "98304",
        "--prompt-cache", "6", "--conversation-cache-mib", "32768", "--conversation-cache-disk-mib", "0"]


def repeat_ids(seed, count):
    if not seed or count < 0:
        raise ValueError("a prompt needs a nonempty token seed and a nonnegative length")
    return (seed * ((count + len(seed) - 1) // len(seed)))[:count]


def fixture_seed(pack):
    model = ModelFile(str(pack))
    meta = json.loads(model.read("meta"))
    arch = (meta.get("gguf_kv") or {}).get("general.architecture", "")
    folder = ROOT / "data" / "bench"
    if arch and (folder / arch).is_dir():
        folder /= arch
    vocab = set(json.loads(model.read("tokenizer/vocab.json")).values())
    types = json.loads(model.read("tokenizer/token_type.json"))
    ids = [int(token) for token in fixture_ids(folder, "prose").split(",")]
    if any(token not in vocab or token < 0 or token >= len(types) for token in ids):
        raise ValueError(f"the fixture {folder / 'prose.ids'} does not match this pack's vocabulary")
    seed = [token for token in ids if types[token] not in (3, 4)]
    if len(set(seed)) < SLOTS:
        raise ValueError("the fixture needs six distinct ordinary tokens for separate request tails")
    return seed, {"architecture": arch, "fixture": str(folder / "prose.ids"), "seed": seed}


def shared_prompts(seed, prefix, tail=512):
    common = repeat_ids(seed, prefix)
    starts = list(dict.fromkeys(seed))[:SLOTS]
    return [common + [token] + repeat_ids(seed, tail - 1) for token in starts]


class RecordedStream:
    def __init__(self, stream, direction, record):
        self.stream, self.direction, self.record = stream, direction, record

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def write(self, text):
        result = self.stream.write(text)
        self.record(self.direction, text)
        return result

    def readline(self, *args):
        text = self.stream.readline(*args)
        if text:
            self.record(self.direction, text)
        return text

    def __iter__(self):
        return self

    def __next__(self):
        text = self.readline()
        if not text:
            raise StopIteration
        return text


class RecordedEngine(ProcessEngine):
    def __init__(self, binary, args, directory, label):
        self.wire = (directory / f"{label}.protocol.jsonl").open("w", encoding="utf-8")
        self.wire_lock = threading.Lock()
        try:
            super().__init__(str(binary), args, log=str(directory / f"{label}.engine.log"))
        except BaseException:
            self.wire.close()
            raise

    def record(self, direction, text):
        with self.wire_lock:
            if not self.wire.closed:
                self.wire.write(json.dumps({"time": time.monotonic(), "direction": direction, "text": text}) + "\n")
                self.wire.flush()

    def _ready_pump(self, proc, out, log=None):
        proc.stdin = RecordedStream(proc.stdin, "stdin", self.record)
        proc.stdout = RecordedStream(proc.stdout, "stdout", self.record)
        super()._ready_pump(proc, out, log)

    def close(self):
        try:
            super().close()
        finally:
            with self.wire_lock:
                self.wire.close()


def run_wave(engine, prompts, max_new=OUTPUT_TOKENS):
    ready = threading.Barrier(len(prompts))
    answers, cancels, threads = queue.Queue(), [WakeEvent() for _ in prompts], []

    def request(index, ids):
        tokens, probabilities = [], []
        start, first = time.monotonic(), None
        try:
            ready.wait(timeout=30)
            for token in engine.generate(ids, max_new, {"temperature": 0, REQUEST_KEY: 5}, cancels[index]):
                if token is None:
                    continue
                first = time.monotonic() if first is None else first
                tokens.append(int(token))
                lp = getattr(token, "lp", None)
                if lp is None or len(lp[1]) != 5 or not all(math.isfinite(v) for v in [lp[0], *(v for _, v in lp[1])]):
                    raise RuntimeError("the engine did not supply finite native top-five log probabilities")
                probabilities.append({"pick": lp[0], "top": lp[1]})
            metrics = dict(engine.last)
            if not tokens or not isinstance(metrics.get("reused"), int):
                raise RuntimeError("the request produced no tokens or no reused-prefix metric")
            answers.put((index, {"tokens": tokens, "logprobs": probabilities, "metrics": metrics,
                                  "prompt_tokens": len(ids), "wall_s": time.monotonic() - start,
                                  "first_token_s": first - start}, None))
        except BaseException as error:
            answers.put((index, None, error))

    for i, ids in enumerate(prompts):
        thread = threading.Thread(target=request, args=(i, ids), daemon=True)
        threads.append(thread)
        thread.start()
    rows, failures = [None] * len(prompts), []
    try:
        deadline = time.monotonic() + 7200
        for _ in prompts:
            index, row, error = answers.get(timeout=max(0.0, deadline - time.monotonic()))
            rows[index] = row
            if error is not None:
                failures.append(f"request {index}: {error}")
                for cancel in cancels:
                    cancel.set()
    except queue.Empty:
        failures.append("the request wave exceeded its two-hour deadline")
    finally:
        if failures:
            for cancel in cancels:
                cancel.set()
            engine.close()
        for thread in threads:
            thread.join(timeout=10)
        if any(thread.is_alive() for thread in threads):
            failures.append("a request thread did not stop after its engine ended")
    if failures:
        raise RuntimeError("; ".join(failures))
    return rows


def compare(reference, actual):
    def signature(row):
        return [(p["pick"].hex(), [(int(token), value.hex()) for token, value in p["top"]])
                for p in row["logprobs"]]

    exact = reference["tokens"] == actual["tokens"] and signature(reference) == signature(actual)
    differences = []
    for expected, found in zip(reference["logprobs"], actual["logprobs"]):
        differences.append(abs(expected["pick"] - found["pick"]))
        differences.extend(abs(a[1] - b[1]) for a, b in zip(expected["top"], found["top"]))
    return {"identical": exact, "max_abs_logprob_delta": max(differences, default=0.0)}


def qualify(factory, seed, report):
    failures = report["failures"] = []
    cases = report["cases"] = []
    prompt = repeat_ids(seed, PROMPT_TOKENS)
    report["prompt_sha256"] = hashlib.sha256(struct.pack(f"<{len(prompt)}i", *prompt)).hexdigest()

    def check(ok, why):
        if not ok:
            failures.append(why)

    def wave(engine, label, prompts, reference=None):
        rows = run_wave(engine, prompts)
        case = {"name": label, "requests": rows, "full_reads": sum(row["metrics"]["reused"] == 0 for row in rows)}
        if reference is not None:
            references = reference if isinstance(reference, list) else [reference] * len(rows)
            case["parity"] = [compare(expected, row) for expected, row in zip(references, rows)]
            check(all(item["identical"] for item in case["parity"]), f"{label}: emitted token or log probability differs")
        cases.append(case)
        print(f"{label}: cached tokens {[row['metrics']['reused'] for row in rows]}, full reads {case['full_reads']}",
              flush=True)
        return rows, case

    engine = factory("staged", False)
    try:
        reference = None
        for stage, copies in enumerate((1, 1, 3, 6, 6, 1), 1):
            rows, case = wave(engine, f"stage-{stage}", [prompt] * copies, reference)
            check(case["full_reads"] == (1 if stage == 1 else 0), f"stage-{stage}: redundant full prompt reads")
            if stage == 1:
                reference = rows[0]
            else:
                check(all(row["metrics"]["reused"] == PROMPT_TOKENS - 1 for row in rows),
                      f"stage-{stage}: the identical prompt was not restored to its final checkpoint")
    finally:
        engine.close()

    engine = factory("cold", False)
    try:
        rows, case = wave(engine, "cold-six", [prompt] * SLOTS, reference)
        check(case["full_reads"] == 1, "cold-six: expected exactly one full prompt read")
        check(sorted(row["metrics"]["reused"] for row in rows) == [0] + [PROMPT_TOKENS - 1] * (SLOTS - 1),
              "cold-six: followers did not restore the identical prompt's final checkpoint")
    finally:
        engine.close()

    for prefix in (16384, 97170):
        prompts = shared_prompts(seed, prefix)
        baseline = factory(f"shared-{prefix}-reference", True)
        try:
            references = [wave(baseline, f"shared-{prefix}-reference-{i}", [ids])[0][0]
                          for i, ids in enumerate(prompts)]
            check(all(row["metrics"]["reused"] == 0 for row in references),
                  f"shared-{prefix}: the reference unexpectedly reused a prefix")
        finally:
            baseline.close()
        engine = factory(f"shared-{prefix}", False)
        try:
            rows, case = wave(engine, f"shared-{prefix}", prompts, references)
            minimum = int(engine.info["prefix_min"])
            check(case["full_reads"] == 1, f"shared-{prefix}: expected exactly one full prompt read")
            check(all(row["metrics"]["reused"] == 0 or minimum <= row["metrics"]["reused"] <= prefix for row in rows),
                  f"shared-{prefix}: a follower has no eligible shared checkpoint")
        finally:
            engine.close()
    return not failures


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) < 2 or (len(args) > 2 and args[2] != "--"):
        print(__doc__, file=sys.stderr)
        return 2
    binary, pack = Path(args[0]).resolve(), Path(args[1]).resolve()
    extra = args[3:]
    directory = Path(tempfile.mkdtemp(prefix="basalt-session-prefix-"))
    report = {"engine": str(binary), "pack": str(pack), "output": str(directory), "engines": {},
              "logprob_precision": "existing protocol: six decimal places; native float bits are not exposed"}
    print(f"Qualification output: {directory}", flush=True)

    def factory(label, reference):
        engine_args = set_args(["--model", str(pack), *BASE], extra)
        if reference:
            engine_args = set_args(engine_args, ["--prompt-cache", "0", "--conversation-cache-mib", "0"])
        engine = RecordedEngine(binary, engine_args, directory, label)
        report["engines"][label] = {"arguments": engine_args, "info": dict(engine.info)}
        if engine.batch != SLOTS or (not reference and int(engine.info.get("prefix_min") or 0) <= 0):
            engine.close()
            raise RuntimeError("the engine must advertise six slots and long-prefix coalescing")
        return engine

    try:
        seed, report["prompt_source"] = fixture_seed(pack)
        passed = qualify(factory, seed, report)
        report["passed"] = passed
        status = 0 if passed else 1
    except (Exception, KeyboardInterrupt) as error:
        report.update(passed=False, error=str(error))
        status = 2
    finally:
        (directory / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Session prefix qualification: {'PASS' if status == 0 else 'FAIL'}; {directory / 'report.json'}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
