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
# Bare --model is rejected in any position: the engine's startup pre-scan reads every such token;
# --model=... is rejected only in option position. Other owned flags likewise: option position only,
# following the engine's own consumption (src/model/flag_table.cpp read_flag): value kinds consume the
# next token, Switch/Custom do not. _noconsume mirrors the Switch/Custom names in
# include/basalt/model/flag_table.inc at this commit (unknown flags error out in the engine anyway).
_owned = {"--gpu", "--gpu-mode", "--serve", "--max-context", "--prompt-cache", "--ppl-out"}
_noconsume = {
    "--decode-timing", "--diag-batch-check", "--diag-fixed-experts", "--diag-gpu-check",
    "--diag-gpu-same", "--diag-main-card-bits", "--diag-serial-prompt", "--diag-sleep-refuse",
    "--diag-teacher", "--diag-tier-frozen", "--diag-tree-verify", "--eos-ids",
    "--exp", "--expert-cache", "--force-zero-doorbell", "--gap-warnings",
    "--gpu-only-full", "--gpu-plan", "--gpu-stages", "--graph-only",
    "--greedy", "--help", "--kv-pool", "--kv-resident",
    "--late-edit-checkpoint", "--mmap-experts", "--no-capture", "--no-pool",
    "--no-prompt-skip", "--no-prompt-split", "--peer-exclusive", "--peer-reserve-mib",
    "--plan-reclaim-mib", "--prefill", "--profile", "--relaxed-drafting",
    "--reproducible", "--resident-budget-gib", "--resident-cpu-experts", "--resident-experts",
    "--route-prior", "--route-tail-skip", "--seed", "--serve",
    "--stage-timing", "--stats", "--stop-eos", "--temperature",
    "--tokens", "--tokens-file", "--top-p", "--trace-gap-ms",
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
        _expect_val = _t.startswith("--") and "=" not in _t and _name not in _noconsume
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
cmd = [a.engine, "--serve", "--model", a.pack, "--gpu", a.gpu]
if a.gpu_mode: cmd += ["--gpu-mode", a.gpu_mode]
cmd += extra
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
