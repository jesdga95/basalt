"""Compare one-row decoding with MTP verification and interleaved sessions.

Run on the full pack with a dedicated scratch directory for the engine logs.
The existing batch_identity protocol reader checks the per-slot grammar of
the responses and their logprob rows. Greedy tokens and logprobs must match
the single-row run, including windows that reject a proposed suffix.
"""
import argparse
from pathlib import Path
import math
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
from batch_identity import Engine, fixture_ids, run_slots  # noqa: E402


def solo(engine, prompt, count, sampling):
    ids, lp = [], []
    engine.send(f"GEN {count} {sampling} logprobs=0 {prompt}")
    while True:
        line = engine.read()
        if line.startswith("ERR"):
            raise RuntimeError(line)
        if line.startswith("DONE"):
            if not ids or not all(math.isfinite(p) and p != -9999 for _, p in lp):
                raise AssertionError("invalid log probability or empty reply")
            if ids != [t for t, _ in lp]:
                raise AssertionError("log probabilities do not cover the emitted tokens")
            return ids, [p for _, p in lp], line
        if line.startswith("T "):
            ids.append(int(line.split()[1]))
        if line.startswith("P "):
            lp.append((int(line.split()[1]), float(line.split()[2])))


def compare(name, expected, actual):
    ids, scores = expected[:2]
    got, values = actual[:2]
    if ids != got:
        i = next((i for i, (a, b) in enumerate(zip(ids, got)) if a != b), min(len(ids),len(got)))
        raise AssertionError(f"{name} token {i}: expected {ids[i:i+4]}, got {got[i:i+4]}")
    if scores != values:
        raise AssertionError(f"{name} changed chosen-token log probabilities")
    print(f"{name} matched {len(ids)} tokens and log probabilities", flush=True)


def run(args):
    prompts = {key: fixture_ids(ROOT / "data/bench/nemochonk", key) for key in ("conv", "prose", "struct")}
    args.logs.mkdir(exist_ok=True, parents=True)
    reference = {}
    for spec, slots in ((0, 1), (4, 1), (4, 4)):
        name = f"spec{spec}-slots{slots}"
        log = args.logs / f"{name}.log"
        cmd = [str(args.engine.resolve()), "--model", str(args.model.resolve()), "--serve",
               "--prompt-cache", "0", "--max-running", str(slots), "--max-context", "8192",
               "--kv", args.kv, "--spec", str(spec)]
        print(name, flush=True)
        engine = Engine(cmd, log)
        try:
            if slots == 1:
                for key, prompt in prompts.items():
                    res = solo(engine, prompt, args.tokens, "temperature=0")
                    print(key, res[-1], flush=True)
                    if not spec:
                        reference[key] = res
                    else:
                        compare("MTP "+key, reference[key], res)
                res = solo(engine, prompts["prose"], args.tokens,
                           "temperature=0.7 seed=79 top_k=32 penalty_last_n=32 penalty_repeat=1.05")
                if not spec:
                    reference["sampled"] = res
                else:
                    compare("MTP seeded", reference["sampled"], res)
            else:
                tasks = ["conv", "struct", "prose", "conv"]
                lp = {}
                replies, _ = run_slots(engine, [(i, prompts[key]) for i,key in enumerate(tasks)],
                                       args.tokens, logprobs=lp)
                for i,key in enumerate(tasks):
                    compare(f"slot {i} {key}", reference[key], (replies[i], lp[i]))
        finally:
            engine.stop()
        if spec and slots == 1:
            accepted = offered = 0
            for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
                if "drafts accepted " in line:
                    parts = line.split("drafts accepted ")[1].split(",")[0].split()
                    accepted += int(parts[0])
                    offered += int(parts[2])
            print(f"Accepted {accepted} of {offered} draft tokens", flush=True)
            if not 0 < accepted < offered:
                raise AssertionError("test needs both accepted and rejected proposals")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--logs", type=Path, required=True)
    p.add_argument("--tokens", type=int, default=96)
    p.add_argument("--kv", choices=("bf16","fp8"), default="bf16")
    run(p.parse_args())
