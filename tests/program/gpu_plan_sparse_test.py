#!/usr/bin/env python3
"""tests/program/gpu_plan_sparse_test.py - --gpu-plan's memory section reads only a pack's header, meta and small
sections: `gpu_plan_sparse_test.py BASALT READ_GUARD_SO PACK...` copies each pack's header, meta, dense.index,
experts.layout, the MTP drafter's index and draft vocabulary and the tokenizer sections into a sparse file of the same size (every other byte a hole), runs
`BASALT --model COPY --serve --gpu-plan` on it under read_guard.c (which ends the process on a read of any other byte),
and checks that the memory section is there and lays out the same weights as the plan of the whole pack, and that the
run read each kept section a few times at most (the start's own reads and the planner's once, not once per plan of the
largest-context search). Exit 77 skips (no pack given)."""
import json
import os
import struct
import subprocess
import sys
import tempfile

KEEP = ("meta", "dense.index", "experts.layout", "mtp/dense.index", "mtp/draft_vocab")
HEADER = 65536
ALIGN = 4096
# the times over a kept section's bytes a plan may read: the start's identification of the pack, the plan's own open and
# the planner's read, with room; a planner that reads the pack for every plan of the search reads it dozens of times
MOST_READS = 8


def sections(path):
    with open(path, "rb") as f:
        head = f.read(HEADER)
    if head[:8] != b"BASALTMF":
        raise SystemExit(f"{path}: not a .basalt pack")
    n = struct.unpack_from("<I", head, 12)[0]
    out = []
    for i in range(n):
        name, off, size = struct.unpack_from("<64sQQ", head, 64 + 128 * i)
        out.append((name.rstrip(b"\0").decode(), off, size))
    return out


def plan(basalt, model, env=None, *args):
    r = subprocess.run([basalt, "--model", model, "--serve", "--gpu-plan", *args],
                       capture_output=True, text=True, env=env, timeout=300)
    if r.returncode != 0:
        raise SystemExit(f"--gpu-plan on {model} exited {r.returncode}: {r.stderr.strip()[-2000:]}")
    return json.loads(r.stdout), r.stderr


def over_read(stderr):
    """The kept ranges read_guard's tally shows read more than MOST_READS times over."""
    out = []
    for line in stderr.splitlines():
        if line.startswith("read_guard tally: "):
            span, n = line[len("read_guard tally: "):].split()
            a, b = (int(x) for x in span.split("-"))
            if int(n) > MOST_READS * (b - a):
                out.append(f"{a}-{b} read {int(n)} bytes")
    return out


def qwen_kv_bytes(basalt, model, env, resident, slots=1):
    # Compare fully backed slots on an idle card, not the elastic pool's starting allocation.
    p, _ = plan(basalt, model, env, "--gpu", "0", "--kv", "int8", "--spec", "0", "--max-running", str(slots),
                "--kv-pool", "full", "--plan-reclaim-mib", "0:131072",
                "--max-context", "262144", "--kv-resident", str(resident))
    # The alternative formats inherit the requested window. K8V4 cannot stream.
    k8v4 = p["memory"]["largest_context"]["k8v4"]
    if resident > 0 and (k8v4["starts"] or k8v4["fits"]):
        raise SystemExit(f"FAIL {model}: --kv-resident {resident} offered K8V4 contexts {k8v4}")
    return sum(c["kv"]["bytes"] for c in p["memory"]["cards"])


def check_qwen_host_copy(basalt, model, env):
    args = ("--gpu", "0", "--kv", "int8", "--spec", "0", "--max-context", "4096")
    for flags, budget in ((("--mmap-experts",), 0), (("--resident-experts", "--resident-budget-gib", "1"), 1 << 30)):
        p, _ = plan(basalt, model, env, *args, *flags)
        m = p["memory"]
        expected = min(budget, m["experts"]["bytes"])
        if m["host"]["expert_bytes"] != expected:
            raise SystemExit(f"FAIL {model}: {flags} expected {expected} host expert bytes, got {m['host']['expert_bytes']}")


def check_qwen_cache(basalt, model, env):
    # Asking for the automatic count should cost the same bytes, including on a mixed-size pack.
    args = ("--gpu", "0", "--kv", "int8", "--spec", "0", "--max-context", "4096")
    auto, _ = plan(basalt, model, env, *args)
    expected = auto["memory"]["cards"][0]["experts"]
    if not expected["count"]:
        return
    exact, _ = plan(basalt, model, env, *args, "--expert-cache", str(expected["count"]))
    card = exact["memory"]["cards"][0]
    actual = card["experts"]
    # Free memory and the verify workspace can change between the two probes.
    room = card["free"] - card["reserve"] - card["used"] + actual["bytes"]
    if room >= expected["bytes"] and any(actual[k] != expected[k] for k in ("count", "bytes")):
        raise SystemExit(f"FAIL {model}: explicit cache {actual} differs from automatic cache {expected}")


def check_split_reads(basalt, model, env):
    # Probe without a pack first. A second card usable for peer mode need not support a split.
    args = ("--gpu", "0,1", "--gpu-mode", "split")
    probe = subprocess.run([basalt, "--gpu-plan", *args], capture_output=True, text=True, env=env, timeout=30)
    if probe.returncode == 2 and "split and tensor run on" in json.loads(probe.stdout)["error"]:
        return
    probe.check_returncode()
    # Plan as if both cards were idle (reclaim is capped at each card's total). An empty cut skips the search.
    p, log = plan(basalt, model, env, *args, "--kv", "int8", "--kv-resident", "32768", "--spec", "0",
                  "--plan-reclaim-mib", "0:131072,1:131072")
    if not p.get("memory") or len(p["memory"]["cards"]) != 2 or "read_guard tally: " not in log:
        raise SystemExit(f"FAIL {model}: missing split plan or read tally: {p.get('memory_reason')}")
    over = over_read(log)
    if over:
        raise SystemExit(f"FAIL {model}: split read a section more than {MOST_READS} times over: {'; '.join(over)}")


def main():
    if len(sys.argv) < 4:
        print("no pack given", file=sys.stderr)
        return 77
    basalt, guard, packs = sys.argv[1], sys.argv[2], sys.argv[3:]
    failed = 0
    with tempfile.TemporaryDirectory() as tmp:
        for pack in packs:
            copy = os.path.join(tmp, os.path.basename(pack))
            keep = [(0, HEADER)]
            with open(pack, "rb") as src, open(copy, "wb") as dst:
                dst.truncate(os.path.getsize(pack))
                dst.seek(0)
                dst.write(src.read(HEADER))
                for name, off, size in sections(pack):
                    if name in KEEP or name.startswith("tokenizer/"):
                        src.seek(off)
                        dst.seek(off)
                        dst.write(src.read(size))
                        # a direct read rounds its end up to the I/O block: the padding after a section, never another's bytes
                        keep.append((off, (off + size + ALIGN - 1) // ALIGN * ALIGN))
            env = dict(os.environ, LD_PRELOAD=guard, READ_GUARD_FILE=copy, READ_GUARD_TALLY="1",
                       READ_GUARD_RANGES=",".join(f"{a}-{b}" for a, b in keep))
            sparse, log = plan(basalt, copy, env)
            whole, _ = plan(basalt, pack)
            over = over_read(log)
            m, w = sparse.get("memory"), whole.get("memory")
            if m is None:
                print(f"FAIL {pack}: no memory section on the sparse copy: {sparse.get('memory_reason')}")
                failed += 1
            elif w is None or [c["weights"] for c in m["cards"]] != [c["weights"] for c in w["cards"]] or \
                    m["largest_context"].keys() != w["largest_context"].keys():
                print(f"FAIL {pack}: the sparse copy's plan differs from the whole pack's")
                failed += 1
            elif "read_guard tally: " not in log:
                print(f"FAIL {pack}: read_guard printed no tally")
                failed += 1
            elif over:
                print(f"FAIL {pack}: the plan read a section more than {MOST_READS} times over: {'; '.join(over)}")
                failed += 1
            else:
                print(f"ok {pack}: {m['verdict']}, weights {[c['weights'] for c in m['cards']]}")
                if sparse["arch"] == "qwen4exp":
                    check_qwen_cache(basalt, copy, env)
                    check_qwen_host_copy(basalt, copy, env)
                    if sparse["visible_count"] >= 2:
                        check_split_reads(basalt, copy, env)
                    args = ("--gpu", "0", "--kv", "k8v4", "--spec", "0", "--max-context", "262144", "--kv-resident")
                    unstreamed, _ = plan(basalt, copy, env, *args, "0")
                    if unstreamed["memory"] is None:
                        print(f"FAIL {pack}: K8V4 without streaming has no plan")
                        failed += 1
                    invalid, _ = plan(basalt, copy, env, *args, "65536")
                    if invalid["memory"] is not None or "--kv-resident" not in invalid["memory_reason"]:
                        print(f"FAIL {pack}: K8V4 with streaming should be unavailable")
                        failed += 1
                    streamed = qwen_kv_bytes(basalt, copy, env, 65536)
                    full = qwen_kv_bytes(basalt, copy, env, 262144)
                    if not 0 < streamed < full:
                        print(f"FAIL {pack}: streamed KV {streamed} bytes, fully resident KV {full} bytes")
                        failed += 1
                    # Each additional slot keeps its own state and borrows the solo session's scratch and RoPE.
                    two = qwen_kv_bytes(basalt, copy, env, 65536, 2)
                    four = qwen_kv_bytes(basalt, copy, env, 65536, 4)
                    if not 0 < two - streamed < streamed or four - streamed != 3 * (two - streamed):
                        print(f"FAIL {pack}: KV bytes for 1, 2 and 4 slots: {streamed}, {two}, {four}")
                        failed += 1
            os.remove(copy)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
