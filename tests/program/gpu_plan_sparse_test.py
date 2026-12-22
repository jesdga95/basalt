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
    p, _ = plan(basalt, model, env, "--gpu", "0", "--kv", "int8", "--spec", "0", "--max-running", str(slots),
                "--max-context", "262144", "--kv-resident", str(resident))
    # The alternative formats inherit the requested window. K8V4 cannot stream.
    k8v4 = p["memory"]["largest_context"]["k8v4"]
    if resident > 0 and (k8v4["starts"] or k8v4["fits"]):
        raise SystemExit(f"FAIL {model}: --kv-resident {resident} offered K8V4 contexts {k8v4}")
    return sum(c["kv"]["bytes"] for c in p["memory"]["cards"])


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
                    args = ("--gpu", "0", "--kv", "k8v4", "--spec", "0", "--max-context", "262144", "--kv-resident")
                    unstreamed, _ = plan(basalt, copy, env, *args, "0")
                    if unstreamed["memory"] is None:
                        print(f"FAIL {pack}: K8V4 without streaming has no plan")
                        failed += 1
                    invalid, _ = plan(basalt, copy, env, *args, "65536")
                    if invalid["memory"] is not None or "--kv-resident" not in invalid["memory_reason"]:
                        print(f"FAIL {pack}: K8V4 with streaming should be unavailable")
                        failed += 1
                    # Two positive windows keep elastic KV out of the comparison.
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
                if sparse["arch"] == "mistral5":
                    for context in ("1023", "9223372036854775807"):
                        for floor in ("on", "full", "100k"):
                            invalid, _ = plan(basalt, copy, env, "--kv", "fp8", "--spec", "0",
                                              "--max-context", context, "--kv-pool", floor)
                            memory = invalid.get("memory") or {}
                            if memory.get("verdict") != "no" or f"--max-context {context} is outside" not in memory.get("why", ""):
                                print(f"FAIL {pack}: --kv-pool {floor} did not reject context {context}")
                                failed += 1
                    pool_args = ("--kv", "fp8", "--spec", "0", "--max-context", "32768", "--max-running", "3")
                    default, _ = plan(basalt, copy, env, *pool_args)
                    elastic, _ = plan(basalt, copy, env, *pool_args, "--kv-pool", "on")
                    reserved, _ = plan(basalt, copy, env, *pool_args, "--kv-pool", "full")
                    default_kv = default["memory"]["cards"][0]["kv"]
                    auto_kv = elastic["memory"]["cards"][0]["kv"]
                    full_kv = reserved["memory"]["cards"][0]["kv"]
                    ceiling = auto_kv.get("pool")
                    if default_kv != auto_kv or auto_kv["bytes"] != 0:
                        print(f"FAIL {pack}: the default and explicit elastic pool must not reserve KV")
                        failed += 1
                    if ceiling is not None:
                        if ceiling <= auto_kv["full"] or full_kv.get("pool") != ceiling:
                            print(f"FAIL {pack}: the elastic pool and full reservation must have the same all-slot ceiling")
                            failed += 1
                        if reserved["memory"]["verdict"] != "no" and full_kv["bytes"] != ceiling:
                            print(f"FAIL {pack}: the full plan did not reserve the all-slot ceiling")
                            failed += 1
            os.remove(copy)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
