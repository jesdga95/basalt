"""Score a Basalt pack against the reference through the engine's `score=N score_top=K` serve mode.
  basalt_score.py --pack FILE.basalt --ref ref.safetensors --out DIR [--smoke] [--top 256] [--engine BIN] [--gpu 0]
  Multi-GPU runs: --gpu 1,2 --gpu-mode tensor --engine-args="--kv int8 --diag-tier-frozen --diag-tier-vram 512" (tensor-mode row collection).
Starts `basalt --serve --ppl-out DIR/rows.txt`, sends one `GEN 1 score=0 score_top=K <ids>` per conversation (the
whole stream is teacher-forced, so every reference row exists), splits the rows file per conversation by byte offset
and writes DIR/conv_NNNN.txt. Conversations longer than --max-context are skipped. Then: score.py REF --basalt
DIR/conv_*.txt [--smoke], which scores the conversations the file names give."""
import argparse, os, shlex, subprocess, sys, time
from pathlib import Path
from safetensors.numpy import load_file
from common import smoke_convs
ap = argparse.ArgumentParser()
ap.add_argument("--pack", required=True); ap.add_argument("--ref", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--smoke", action="store_true"); ap.add_argument("--top", type=int, default=256)
ap.add_argument("--engine", default=str(Path(__file__).resolve().parents[2] / "bin" / "basalt"), help="the basalt binary (default: bin/basalt in the repo)"); ap.add_argument("--gpu", default="0")
ap.add_argument("--gpu-mode", default="", help="engine --gpu-mode value (e.g. tensor; requires a multi-GPU --gpu list)")
ap.add_argument("--engine-args", default="", help="extra engine argv, shlex-split (pass with equals: --engine-args='--kv int8 --diag-tier-frozen'); must not set --model/--gpu/--gpu-mode/--serve/--max-context/--prompt-cache/--ppl-out (the collector owns those)")
ap.add_argument("--max-context", type=int, default=5120); ap.add_argument("--ppl-t", type=int, default=16); ap.add_argument("--limit", type=int)
# --gpu-mode/--engine-args made some formerly unique option prefixes ambiguous (--g, --eng, ...);
# expand the legacy spellings so existing invocations keep working.
_legacy = {"--e": "--engine", "--en": "--engine", "--eng": "--engine", "--engi": "--engine", "--engin": "--engine",
          "--g": "--gpu", "--gp": "--gpu"}
_argv = []
for _t in sys.argv:
    _h, sep, _v = _t.partition("=")
    _argv.append(_legacy.get(_h, _h) + sep + _v if _h in _legacy else _t)
a = ap.parse_args(_argv[1:])
try:
    extra = shlex.split(a.engine_args)
except ValueError as e:
    ap.error(f"--engine-args: {e}")
# Reject flags the collector owns, so passthrough cannot silently override the pack/GPU selection.
# Two layers: the collector's own flags are emitted AFTER the passthrough (the engine assigns
# left-to-right, last wins, and its --model pre-scan takes the last match), and the walk below
# rejects owned flags in option position outright. Bare --model is rejected in any position (the
# pre-scan reads every such token); --model=... only in option position. Consumption follows the
# engine's read_flag (src/model/flag_table.cpp): value kinds and required-value customs consume the
# next token; Switch and peek-style customs (_noconsume) and unknown flags (the engine rejects them)
# do not. Sets mirror include/basalt/model/flag_table.inc kinds plus the required-value customs in
# src/program/cli/arguments.cpp at this commit.
_owned = {"--gpu", "--gpu-mode", "--serve", "--max-context", "--prompt-cache", "--ppl-out"}
_consume = {
    "--adapt-decay", "--adapt-every", "--adapt-swaps", "--adapter",
    "--checkpoint-pool-mib", "--conversation-cache-dir", "--conversation-cache-disk-mib", "--conversation-cache-disk-min-tokens",
    "--conversation-cache-disk-queue-mib", "--conversation-cache-eviction", "--conversation-cache-mib", "--conversation-cache-min-free-mib",
    "--conversation-cache-min-tokens", "--conversation-cache-page-lock", "--conversation-cache-park-mode", "--conversation-cache-prefault-mib",
    "--conversation-cache-slots", "--conversation-idle-seconds", "--diag-drafter-gpu", "--diag-dump",
    "--diag-gpu-cut", "--diag-gpu-ref", "--diag-gpu-trace", "--diag-logits",
    "--diag-rows", "--diag-tensor-link", "--diag-tier-ram", "--diag-tier-vram",
    "--dmtp-weights", "--draft-experts", "--draft-log", "--draft-vocab",
    "--drafter", "--dump-final-r", "--dump-mixed", "--dump-residual",
    "--dump-routing", "--eos-ids", "--expert-cache", "--expert-profile",
    "--expert-profile-save", "--expert-profile-save-every", "--gpu", "--gpu-mode",
    "--gpu-share", "--grammar", "--image", "--image-at",
    "--image-pad-id", "--kv", "--kv-disk", "--kv-pool",
    "--kv-resident", "--max-context", "--max-new", "--max-running",
    "--model", "--more-samplers", "--mtp-max-t", "--mtp-window",
    "--peer-adapt-swaps", "--peer-reserve-mib", "--plan-reclaim-mib", "--ple-delay-us",
    "--ple-inflight", "--ple-io", "--ple-row-cache", "--pool-affinity",
    "--pool-workers", "--ppl-base", "--ppl-out", "--prefill-cpu-share",
    "--prefill-until", "--prompt-cache", "--prompt-cache-every", "--prompt-cache-root",
    "--ram-reserve-mib", "--resident-budget-gib", "--rope-freq-base", "--rope-freq-scale",
    "--rope-scaling", "--script-filter", "--seed",
    "--shared-expert-arena", "--short-read", "--spec", "--spec-corrupt",
    "--spec-oracle", "--stall-seconds", "--suffix-draft", "--tail-role-token",
    "--temperature", "--tokens", "--tokens-file", "--top-k",
    "--top-p", "--trace-dir", "--turn-token", "--vram-reserve-mib",
    "--vram-segment-mib", "--yarn-attn-factor", "--yarn-beta-fast", "--yarn-beta-slow",
    "--yarn-ext-factor", "--yarn-orig-ctx",
}
_noconsume = {
    "--decode-timing", "--diag-batch-check", "--diag-fixed-experts", "--diag-gpu-check",
    "--diag-gpu-same", "--diag-main-card-bits", "--diag-serial-prompt", "--diag-sleep-refuse",
    "--diag-teacher", "--diag-tier-frozen", "--diag-tree-verify", "--exp",
    "--force-zero-doorbell", "--gap-warnings", "--gpu-only-full", "--gpu-plan",
    "--gpu-stages", "--graph-only", "--greedy", "--help",
    "--late-edit-checkpoint", "--mmap-experts", "--no-capture", "--no-pool",
    "--no-prompt-skip", "--no-prompt-split", "--peer-exclusive", "--prefill",
    "--profile", "--relaxed-drafting", "--reproducible", "--resident-cpu-experts",
    "--resident-experts", "--route-prior", "--route-tail-skip", "--serve",
    "--stage-timing", "--stats", "--stop-eos", "--trace-gap-ms",
    "--trace-ring", "--vision", "--vision-external", "--vram-elastic",
    "--wait-stats",
}
_bad = set()
_expect_val = False
for _t in extra:
    _name = _t.partition("=")[0]
    if _t == "--model":
        _bad.add("--model")
        _expect_val = False
    elif _expect_val:
        _expect_val = False
    elif _name in _owned or _name == "--model":
        _bad.add(_name)
    else:
        _expect_val = _t.startswith("--") and "=" not in _t and _name in _consume
if _bad:
    ap.error(f"--engine-args must not set collector-owned flags {', '.join(sorted(_bad))}; use the collector's --gpu/--gpu-mode/--max-context options")
for what, path in (("--pack", a.pack), ("--ref", a.ref), ("--engine", a.engine)):
    if not os.path.isfile(path): ap.error(f"{what} {path}: no such file")
t = load_file(a.ref); off, ro, toks = t["conv_off"], t["row_off"], t["tokens"]
convs = smoke_convs(off) if a.smoke else [c for c in range(len(off) - 1) if off[c + 1] - off[c] <= a.max_context]
if a.limit: convs = convs[:a.limit]
os.makedirs(a.out, exist_ok=True)
rows = os.path.join(a.out, "rows.txt")
if os.path.exists(rows): os.remove(rows)
log = open(os.path.join(a.out, "engine.log"), "w")
cmd = [a.engine, "--serve"] + extra + ["--model", a.pack, "--gpu", a.gpu]
if a.gpu_mode: cmd += ["--gpu-mode", a.gpu_mode]
cmd += ["--max-context", str(a.max_context), "--prompt-cache", "0", "--ppl-out", rows]
eng = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
for line in eng.stdout:
    if line.startswith("READY"): break
else: sys.exit("engine exited before READY; see " + log.name)
t0 = time.time(); prev = 0; used = []
for n, c in enumerate(convs):
    c0, c1 = int(off[c]), int(off[c + 1])
    nz = [i - c0 for i in range(c0, c1) if ro[i + 1] > ro[i]]
    if not nz:
        open(os.path.join(a.out, f"conv_{c:04d}.txt"), "wb").write(b""); used.append(c); continue
    first_pos = nz[0]
    ids = ",".join(map(str, toks[c0:c1].tolist()))
    eng.stdin.write(f"GEN 1 score={first_pos} score_top={a.top} ppl_t={a.ppl_t} {ids}\n"); eng.stdin.flush()
    for line in eng.stdout:
        if line.startswith("ERR"): sys.exit(f"conv {c}: {line.strip()}")
        if line.startswith("DONE"): break
    else: sys.exit("engine exited; see " + log.name)
    size = os.path.getsize(rows)
    with open(rows, "rb") as f: f.seek(prev); chunk = f.read(size - prev)
    open(os.path.join(a.out, f"conv_{c:04d}.txt"), "wb").write(chunk); prev = size; used.append(c)
    print(f"{n+1}/{len(convs)} conv {c} {len(chunk.splitlines())} rows {time.time()-t0:.0f}s", flush=True)
eng.stdin.write("QUIT\n"); eng.stdin.flush()
try: eng.wait(timeout=60)
except subprocess.TimeoutExpired: eng.kill()
open(os.path.join(a.out, "convs.txt"), "w").write(" ".join(map(str, used)))
print("SCORE_RUN_DONE", len(used), "conversations", f"{time.time()-t0:.0f}s")
