"""Concurrent-batch KLD bench: suite builder and paired report (CPU parts).

A lossy setting can look free one conversation at a time and cost accuracy only when
many conversations decode together and compete for the same expert tiers. This tool
prepares that measurement: `suite` writes a manifest of fixed token windows per text
kind (the bench fixtures plus degenerate controls, deterministic by seed), and
`report` summarises ppl_gate rows.tsv runs per arm, paired against a base run on the
same rows. Driving the engine at batch width over a suite is bench-runner work; this
tool owns the suite and the numbers so arms stay comparable.

    python3 tools/concurrent_kld.py suite OUT.json [--window 2048] [--seed 1234]
    python3 tools/concurrent_kld.py report --base DIR --arm NAME=DIR [--arm NAME=DIR ...]

rows.tsv columns follow tools/ppl_gate.py: chunk, pos, token, nll, base nll, kld,
same-top1, top1, -, |dlogp|.
"""

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read_ids(path):
    text = Path(path).read_text().strip()
    return [int(t) for t in text.replace(",", " ").split()] if text else []


def windows(tokens, size, count):
    # The bench fixtures are short prompts the bench repeats; cycle them so every
    # window is full and the builder always terminates.
    if not tokens:
        return []
    n = len(tokens)
    return [[tokens[(i * size + j) % n] for j in range(size)] for i in range(count)]


def build_suite(window, seed, per_kind=4):
    fixtures = {
        kind: read_ids(ROOT / "data" / "bench" / f"{kind}.ids")
        for kind in ("conv", "struct", "prose")
    }
    suite = []
    for kind, tokens in fixtures.items():
        for i, w in enumerate(windows(tokens, window, per_kind)):
            suite.append({"kind": kind, "index": i, "tokens": w})
    rng = random.Random(seed)
    conv = fixtures["conv"]
    shuffled = conv[:]
    rng.shuffle(shuffled)
    for i, w in enumerate(windows(shuffled, window, per_kind)):
        suite.append({"kind": "degenerate-shuffled", "index": i, "tokens": w})
    sources = [fixtures[k] for k in ("conv", "struct", "prose") if fixtures[k]]
    topic = []
    offsets = [0] * len(sources)
    turn = 0
    while sources and len(topic) < window * per_kind:
        src = sources[turn % len(sources)]
        off = offsets[turn % len(sources)]
        take = [src[(off + j) % len(src)] for j in range(64)]
        topic.extend(take)
        offsets[turn % len(sources)] += 64
        turn += 1
    for i, w in enumerate(windows(topic, window, per_kind)):
        suite.append({"kind": "degenerate-topic", "index": i, "tokens": w})
    long_tokens = read_ids(ROOT / "data" / "bench" / "prefill.ids")
    heads = [max(t) for t in fixtures.values() if t] + [max(long_tokens) if long_tokens else 0]
    hi = max(heads) + 1
    rand = [rng.randrange(hi) for _ in range(window * per_kind)]
    for i, w in enumerate(windows(rand, window, per_kind)):
        suite.append({"kind": "degenerate-random", "index": i, "tokens": w})
    return suite


def read_rows(path):
    rows = {}
    with open(path) as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if len(f) < 10:
                continue
            rows[(int(f[0]), int(f[1]))] = f
    return rows


def stats(rows):
    klds = sorted(float(f[5]) for f in rows.values())
    n = len(klds)
    if n == 0:
        return None
    same = sum(int(f[6]) for f in rows.values())
    return {
        "rows": n,
        "kld_mean": sum(klds) / n,
        "kld_median": (klds[n // 2] + klds[(n - 1) // 2]) / 2,
        "kld_p99": klds[min(n - 1, int(round(0.99 * (n - 1))))],
        "same_top1_pct": 100.0 * same / n,
    }


def report(base_dir, arms):
    base = read_rows(Path(base_dir) / "rows.tsv")
    out = {"base": stats(base), "arms": {}}
    for name, directory in arms:
        rows = read_rows(Path(directory) / "rows.tsv")
        entry = stats(rows)
        common = sorted(set(base) & set(rows))
        if entry is not None and common:
            entry["paired_rows"] = len(common)
            entry["paired_dkld_mean"] = sum(
                abs(float(rows[k][5]) - float(base[k][5])) for k in common) / len(common)
            entry["identical_pct"] = 100.0 * sum(
                rows[k][3:] == base[k][3:] for k in common) / len(common)
        out["arms"][name] = entry
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("suite", help="write the suite manifest JSON")
    s.add_argument("out")
    s.add_argument("--window", type=int, default=2048)
    s.add_argument("--seed", type=int, default=1234)
    r = sub.add_parser("report", help="paired KLD report over ppl_gate row files")
    r.add_argument("--base", required=True, help="base (exact) run directory with rows.tsv")
    r.add_argument("--arm", action="append", required=True, metavar="NAME=DIR")
    args = ap.parse_args(argv)
    if args.mode == "suite":
        suite = build_suite(args.window, args.seed)
        Path(args.out).write_text(json.dumps({"window": args.window, "seed": args.seed,
                                              "entries": len(suite),
                                              "kinds": sorted({e["kind"] for e in suite}),
                                              "suite": suite}) + "\n")
        print(f"suite: {len(suite)} windows, kinds {sorted({e['kind'] for e in suite})}")
        return 0
    arms = []
    for item in args.arm:
        name, _, directory = item.partition("=")
        if not directory:
            ap.error(f"--arm {item} is not NAME=DIR")
        arms.append((name, directory))
    print(json.dumps(report(args.base, arms), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
