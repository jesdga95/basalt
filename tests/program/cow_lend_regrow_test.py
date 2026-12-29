#!/usr/bin/env python3
"""Two COW-sharing slots interacting with a partially lent segmented arena, constrained regrow, and retry (`--serve`).

    cow_lend_regrow_test.py ENGINE MODEL.basalt [--tokens N] [--prefix-len N] [--cut-len N]
                            [--fixtures DIR] [--prefill N] [ENGINE ARGS...]

Covers the full elastic-KV + COW prefix-sharing + segmented expert-cache interaction:
  1. Build genuinely distinct prompts from the bench body tokens with explicit chat turn boundaries
     (`root_boundary` at `cut_len`, `turn_boundary` at `prefix_len`) and assert exact common-prefix
     lengths before starting so both full-resident and partially-offloaded packs create checkpoints.
  2. Start a multi-slot elastic-KV server (`--max-running 3`, `--prompt-cache 16`,
     `--prompt-cache-root <cut_len>`, `--prompt-cache-every <cut_len>`, explicit `temperature=0`):
     - Run Slot 0 on `prefix + tail_a`, then Slot 1 on `prefix + tail_b` so Slot 1 COW-shares the
       read-only prefix checkpoint at `prefix_len` (`REUSED == prefix_len`).
     - Apply VRAM pressure and grow Slot 2 so the segmented expert cache lends tail segments.
     - Rewind and privatize Slot 1 at `cut_len < prefix_len` (`REUSED == cut_len`) with a distinct
       tail while Slot 0 still owns the read-only prefix.
     - Trim Slot 2 under a constrained VRAM budget so regrow stays below full capacity, then release
       the budget constraint and retry regrow back to `full_slots`.
     - Decode follow-up turns on both Slot 0 and Slot 1, plus a concurrent two-slot batched decode.
  3. Capture isolated single-slot greedy (`temperature=0`) references with matched `--expert-cache`
     slot counts and require token-for-token equality across every step (`a1`, `b1`, `b_priv`, `a2`,
     and `b_follow`) for PASS.
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from greedy_identity import set_args  # noqa: E402
from model_file import ModelFile  # noqa: E402

BAD_LOG = re.compile(r"launch failure|illegal memory access|cudaError|refilling the cache failed|could not be captured")
CACHE_MOVE_RE = re.compile(r"the expert cache (\d+) -> (\d+) slots")
WHOLE_AGAIN_RE = re.compile(r"the expert cache is whole again after a deferred regrow \((\d+) slots\)")


def default_fixtures(model: str) -> Path:
    base = ROOT / "data" / "bench"
    low = Path(model).name.lower()
    if "inkling" in low and (base / "inkling2" / "conv.ids").is_file():
        return base / "inkling2"
    return base


def read_id_lines(path: Path) -> list[list[int]]:
    lines: list[list[int]] = []
    for raw in path.read_text().splitlines():
        ids = [int(t) for t in raw.split(",") if t.strip()]
        if ids:
            lines.append(ids)
    return lines


def common_prefix_len(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def resolve_turn_tokens(model_path: str, fixtures: Path) -> tuple[int, int, int, int, bool]:
    """Return (turn_token, user_role, reply_role, system_role, from_pack_vocab)."""
    try:
        mf = ModelFile(model_path, versions=(1, 2, 3))
        vocab = json.loads(mf.read("tokenizer/vocab.json"))
        turn = vocab.get("<|im_start|>")
        reply = vocab.get("assistant")
        system = vocab.get("system", -1)
        user = vocab.get("user")
        if isinstance(turn, int) and isinstance(reply, int) and isinstance(user, int):
            return turn, user, reply, system if isinstance(system, int) else -1, True
    except (OSError, ValueError, KeyError, struct.error):
        pass

    # Fallback for synthetic packs without tokenizer/vocab.json: infer from prefill.ids header/footer.
    prefill = fixtures / "prefill.ids"
    if prefill.is_file():
        lines = read_id_lines(prefill)
        if len(lines) >= 3 and len(lines[0]) >= 2:
            turn = lines[0][0]
            user = lines[0][1]
            reply = -1
            for i in range(len(lines[-1]) - 1):
                if lines[-1][i] == turn:
                    reply = lines[-1][i + 1]
                    break
            if reply >= 0 and user != reply:
                return turn, user, reply, -1, False
    raise RuntimeError(f"cannot resolve <|im_start|>/user/assistant token ids from {model_path} or {fixtures}")


def load_body_tokens(fixtures: Path, exclude: set[int]) -> list[int]:
    """Read the real body token stream (longest line of prefill.ids, never the short header line)."""
    prefill = fixtures / "prefill.ids"
    if prefill.is_file():
        lines = read_id_lines(prefill)
        if not lines:
            raise RuntimeError(f"empty prefill fixture: {prefill}")
        body = max(lines, key=len)
    else:
        body = []
        for name in ("conv.ids", "struct.ids", "prose.ids"):
            for line in read_id_lines(fixtures / name):
                body.extend(line)
    filtered = [t for t in body if t not in exclude]
    if len(filtered) < 128:
        raise RuntimeError(f"fixture {fixtures} yielded too few usable body tokens ({len(filtered)})")
    return filtered


def take_distinct_slice(body: list[int], offset: int, length: int, forbidden_first: set[int]) -> tuple[list[int], int]:
    """Take a contiguous non-repeating slice from body whose first token is not in forbidden_first."""
    pos = offset
    while pos + length <= len(body) and body[pos] in forbidden_first:
        pos += 1
    if pos + length > len(body):
        raise RuntimeError(f"body fixture ({len(body)} tokens) exhausted at offset {offset} for length {length}")
    return body[pos:pos + length], pos + length


class VramHog:
    """Subprocess holding deterministic cudaMalloc slabs so the test can constrain and relax live GPU VRAM."""

    HELPER = r"""
import ctypes, sys
cudart = ctypes.CDLL("libcudart.so")
cudart.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
cudart.cudaFree.argtypes = [ctypes.c_void_p]
cudart.cudaMemGetInfo.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
ptrs = []
def info():
    f, t = ctypes.c_size_t(), ctypes.c_size_t()
    rc = cudart.cudaMemGetInfo(ctypes.byref(f), ctypes.byref(t))
    return rc, f.value, t.value
for raw in sys.stdin:
    parts = raw.strip().split()
    if not parts:
        continue
    cmd = parts[0]
    if cmd == "INFO":
        rc, f, t = info()
        print(f"OK {rc} {f} {t}", flush=True)
    elif cmd == "ALLOC":
        mb = int(parts[1])
        p = ctypes.c_void_p()
        rc = cudart.cudaMalloc(ctypes.byref(p), mb * (1 << 20))
        if rc == 0:
            ptrs.append((p, mb))
        _, f, t = info()
        print(f"OK {rc} {len(ptrs)} {f} {t}", flush=True)
    elif cmd == "FREE_ALL":
        for p, _ in reversed(ptrs):
            cudart.cudaFree(p)
        ptrs.clear()
        _, f, t = info()
        print(f"OK 0 0 {f} {t}", flush=True)
    elif cmd == "QUIT":
        for p, _ in reversed(ptrs):
            cudart.cudaFree(p)
        ptrs.clear()
        print("BYE", flush=True)
        break
"""

    def __init__(self) -> None:
        self.p = subprocess.Popen([sys.executable, "-c", self.HELPER], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)

    def mem_info(self) -> tuple[int, int]:
        assert self.p.stdin and self.p.stdout
        self.p.stdin.write("INFO\n")
        self.p.stdin.flush()
        f = self.p.stdout.readline().split()
        if len(f) < 4 or f[0] != "OK" or int(f[1]) != 0:
            raise RuntimeError(f"VramHog INFO failed: {f}")
        return int(f[2]), int(f[3])

    def alloc_mib(self, mib: int) -> tuple[int, int]:
        assert self.p.stdin and self.p.stdout
        self.p.stdin.write(f"ALLOC {mib}\n")
        self.p.stdin.flush()
        f = self.p.stdout.readline().split()
        if len(f) < 5 or f[0] != "OK" or int(f[1]) != 0:
            raise RuntimeError(f"VramHog ALLOC {mib} MiB failed: {f}")
        return int(f[3]), int(f[4])

    def free_all(self) -> tuple[int, int]:
        assert self.p.stdin and self.p.stdout
        self.p.stdin.write("FREE_ALL\n")
        self.p.stdin.flush()
        f = self.p.stdout.readline().split()
        if len(f) < 5 or f[0] != "OK":
            raise RuntimeError(f"VramHog FREE_ALL failed: {f}")
        return int(f[3]), int(f[4])

    def close(self) -> None:
        try:
            if self.p.stdin:
                self.p.stdin.write("QUIT\n")
                self.p.stdin.flush()
            self.p.wait(timeout=15)
        except Exception:
            self.p.kill()


class Engine:
    def __init__(self, cmd: list[str], log_path: Path):
        self.log_path = log_path
        self.log = open(log_path, "w")
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                                  text=True, bufsize=1)
        self.info: dict[str, str] = {}
        while True:
            line = self.p.stdout.readline()
            if not line:
                self.log.flush()
                tail = log_path.read_text(errors="replace")[-3000:]
                raise RuntimeError(f"engine exited before READY (see {log_path}):\n{tail}")
            line = line.rstrip("\n")
            if line.startswith("INFO "):
                self._parse_info(line)
            if line.startswith("READY"):
                break

    def _parse_info(self, line: str) -> None:
        for tok in line.split()[1:]:
            if "=" in tok:
                k, v = tok.split("=", 1)
                self.info[k] = v

    def send(self, line: str) -> None:
        assert self.p.stdin is not None
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def read(self) -> str:
        assert self.p.stdout is not None
        line = self.p.stdout.readline()
        if not line:
            self.log.flush()
            tail = self.log_path.read_text(errors="replace")[-2000:]
            raise RuntimeError(f"engine exited unexpectedly:\n{tail}")
        line = line.rstrip("\n")
        if line.startswith("ERR"):
            raise RuntimeError(line)
        return line

    def card0_stats(self) -> tuple[int, int, int]:
        """Return (live_expert_slots, expert_mib, kv_mib) for card 0 from INFO cards= (-1 if unavailable)."""
        cards = self.info.get("cards", "")
        if not cards:
            return -1, -1, -1
        parts = cards.split(";")[0].split("/")
        if len(parts) < 5:
            return -1, -1, -1
        kv_mib = int(parts[4]) if parts[4].isdigit() else -1
        return int(parts[1]), int(parts[3]), kv_mib

    def xmap_slots(self) -> tuple[int, int, int, int, int]:
        """Issue STATS and return (xmap_vram_cells, xmap_total_cells, live_slots, expert_mib, kv_mib)."""
        # stats_tick writes XMAP, then INFO cards when placement changes. A second forced map
        # brackets that optional line even when readline already buffered it in userspace.
        for _ in range(2):
            self.send("STATS")
            while True:
                line = self.read()
                if line.startswith("INFO "):
                    self._parse_info(line)
                elif line.startswith("XMAP "):
                    homes = line.split()[3]
                    break
        live_slots, expert_mib, kv_mib = self.card0_stats()
        if live_slots < 0:
            raise RuntimeError("missing live card statistics; cannot match reference residency")
        return homes.count("0"), len(homes), live_slots, expert_mib, kv_mib

    def turn(self, slot: int, ids: list[int], max_new: int) -> tuple[list[int], int]:
        self.send(f"BGEN {slot} {max_new} temperature=0 {','.join(map(str, ids))}")
        toks: list[int] = []
        reused = -1
        while True:
            line = self.read()
            f = line.split()
            if not f:
                continue
            if f[0] == "INFO":
                self._parse_info(line)
            elif f[0] == "T":
                toks.append(int(f[1]))
            elif f[0] == "BT" and int(f[1]) == slot:
                toks.extend(int(x) for x in f[2:])
            elif f[0] == "REUSED":
                reused = int(f[1])
            elif f[0] == "BWAIT":
                raise RuntimeError(f"slot {slot} admission waiting/refused: {line}")
            elif f[0] == "BADM" and int(f[1]) == slot and f[2] == "0":
                return toks, reused
            elif f[0] == "BDONE" and int(f[1]) == slot:
                return toks, reused

    def run_pair(self, jobs: list[tuple[int, list[int]]], max_new: int) -> tuple[dict[int, list[int]], dict[int, int]]:
        """Submit two slots concurrently with explicit temperature=0 and verify both decode together."""
        toks: dict[int, list[int]] = {b: [] for b, _ in jobs}
        reused: dict[int, int] = {b: -1 for b, _ in jobs}
        live: set[int] = set()

        def submit_one(b: int, ids: list[int]) -> None:
            self.send(f"BGEN {b} {max_new} temperature=0 {','.join(map(str, ids))}")
            while True:
                line = self.read()
                f = line.split()
                if not f:
                    continue
                if f[0] == "INFO":
                    self._parse_info(line)
                elif f[0] == "REUSED":
                    reused[b] = int(f[1])
                elif f[0] == "T":
                    toks[b].append(int(f[1]))
                elif f[0] == "BT":
                    toks[int(f[1])].extend(int(x) for x in f[2:])
                elif f[0] == "BDONE":
                    live.discard(int(f[1]))
                elif f[0] == "BWAIT":
                    raise RuntimeError(f"concurrent slot {b} refused/wait: {line}")
                elif f[0] == "BADM" and int(f[1]) == b:
                    if f[2] in ("1", "2"):
                        live.add(b)
                    return

        for b, ids in jobs:
            submit_one(b, ids)
        while live:
            line = self.read()
            f = line.split()
            if not f:
                continue
            if f[0] == "INFO":
                self._parse_info(line)
            elif f[0] == "BT":
                toks[int(f[1])].extend(int(x) for x in f[2:])
            elif f[0] == "BDONE":
                live.discard(int(f[1]))
        return toks, reused

    def stop(self) -> None:
        try:
            self.send("QUIT")
            self.p.wait(timeout=60)
        except Exception:
            self.p.kill()
        finally:
            self.log.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine")
    ap.add_argument("model")
    ap.add_argument("--tokens", type=int, default=24)
    ap.add_argument("--prefix-len", type=int, default=4096)
    ap.add_argument("--cut-len", type=int, default=2048)
    ap.add_argument("--prefill", type=int, default=512)
    ap.add_argument("--max-context", type=int, default=16384)
    ap.add_argument("--vram-reserve-mib", type=int, default=512)
    ap.add_argument("--fixtures", default="")
    args, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]

    if args.tokens < 1:
        ap.error("--tokens must be positive")
    if args.cut_len < 256 or args.prefix_len < args.cut_len + 256:
        raise RuntimeError(f"need cut_len >= 256 and prefix_len >= cut_len + 256, got {args.cut_len}, {args.prefix_len}")
    if args.cut_len % args.prefill != 0 or args.prefix_len % args.prefill != 0:
        raise RuntimeError(
            f"cut_len ({args.cut_len}) and prefix_len ({args.prefix_len}) must be multiples of --prefill ({args.prefill}) "
            "so resumed and full-prefill prompt chunks share identical boundaries")

    fixtures = Path(args.fixtures) if args.fixtures else default_fixtures(args.model)
    turn_tok, user_role, reply_role, system_role, from_vocab = resolve_turn_tokens(args.model, fixtures)
    body = load_body_tokens(fixtures, exclude={turn_tok})

    # Place real chat turn boundaries at cut_len (pinned root) and prefix_len (turn checkpoint) so checkpoints
    # are created even on partially-offloaded packs where --prompt-cache-every is disabled.
    part0 = body[:args.cut_len]
    part1 = [turn_tok, user_role] + body[args.cut_len:args.prefix_len - 2]
    prefix = part0 + part1
    if len(prefix) != args.prefix_len:
        raise RuntimeError(f"internal prefix length mismatch: {len(prefix)} != {args.prefix_len}")

    cur = args.prefix_len
    tail_a_body, cur = take_distinct_slice(body, cur, 38, forbidden_first={turn_tok})
    tail_a = [turn_tok, reply_role] + tail_a_body
    tail_b, cur = take_distinct_slice(body, cur + 32, 40, forbidden_first={turn_tok, tail_a[0]})
    # Privatization writes one full --prefill chunk after cut_len followed by a turn checkpoint at
    # priv_turn_len = cut_len + prefill so Step 5's post-regrow follow-up resumes cleanly from privatized KV
    # without inheriting lent-residency decode rounding from Step 3's generated tokens.
    tail_c_stem, cur = take_distinct_slice(body, cur + 32, args.prefill, forbidden_first={turn_tok, prefix[args.cut_len]})
    tail_c_end, cur = take_distinct_slice(body, cur + 32, 38, forbidden_first={turn_tok})
    tail_c = tail_c_stem + [turn_tok, reply_role] + tail_c_end
    # Step 5 resumes Slot 0 directly from the shared turn checkpoint at prefix_len (exact --prefill multiple)
    # so it verifies Slot 0's intact 0..prefix_len KV without inheriting Step 1's pre-lend decode rounding.
    follow_a, cur = take_distinct_slice(body, cur + 32, 32, forbidden_first={turn_tok, tail_a[0], tail_b[0]})
    follow_b, cur = take_distinct_slice(body, cur + 32, 32, forbidden_first={turn_tok, tail_c_end[0]})
    short_prompt, cur = take_distinct_slice(body, cur + 32, 32, forbidden_first={turn_tok})

    # Long pressure prompt for Slot 2 to force elastic KV lending from the segmented expert cache.
    press_pool = body[cur:] + body
    pressure_prompt = press_pool[:8192]

    priv_turn_len = args.cut_len + args.prefill
    prompt_a1 = prefix + tail_a
    prompt_a2 = prefix + follow_a
    prompt_b1 = prefix + tail_b
    prompt_b_priv = prefix[:args.cut_len] + tail_c
    prompt_b_follow = prefix[:args.cut_len] + tail_c_stem + follow_b

    # Assert exact common-prefix lengths and distinct tails before starting any engine.
    cp_ab = common_prefix_len(prompt_a1, prompt_b1)
    cp_aa2 = common_prefix_len(prompt_a2, prompt_a1)
    cp_pa = common_prefix_len(prompt_b_priv, prompt_a1)
    cp_pb = common_prefix_len(prompt_b_priv, prompt_b1)
    cp_pf = common_prefix_len(prompt_b_follow, prompt_b_priv)
    if cp_ab != args.prefix_len:
        raise RuntimeError(f"expected common_prefix(a1, b1) == {args.prefix_len}, got {cp_ab}")
    if cp_aa2 != args.prefix_len:
        raise RuntimeError(f"expected common_prefix(a2, a1) == {args.prefix_len}, got {cp_aa2}")
    if cp_pa != args.cut_len or cp_pb != args.cut_len:
        raise RuntimeError(f"expected common_prefix(b_priv, a1/b1) == {args.cut_len}, got {cp_pa}/{cp_pb}")
    if cp_pf != priv_turn_len:
        raise RuntimeError(f"expected common_prefix(b_follow, b_priv) == {priv_turn_len}, got {cp_pf}")
    if tail_a == tail_b or tail_b == tail_c[:len(tail_b)] or tail_a == tail_c[:len(tail_a)]:
        raise RuntimeError("tail_a, tail_b, and tail_c must all be distinct")
    if prompt_b_priv[args.cut_len:args.cut_len + 40] == prompt_a1[args.cut_len:args.cut_len + 40]:
        raise RuntimeError("privatization tail must diverge from original prefix at cut_len")
    if turn_tok in part0 or prompt_a1[args.cut_len] != turn_tok or prompt_a1[args.prefix_len] != turn_tok:
        raise RuntimeError("turn boundaries are not placed at exact cut_len and prefix_len")
    if prompt_b_priv[priv_turn_len] != turn_tok or prompt_b_priv[priv_turn_len + 1] != reply_role:
        raise RuntimeError("privatization turn boundary is not placed at exact cut_len + prefill")
    if prompt_a1[args.cut_len + 1] in (system_role, reply_role):
        raise RuntimeError("root boundary role token must not be system or reply role")
    print(f"prompts verified:    body={len(body)} tok turn_tok={turn_tok} user={user_role} reply={reply_role} "
          f"common(a1,b1)={cp_ab} common(a2,a1)={cp_aa2} common(b_priv,a1)={cp_pa} common(b_priv,b1)={cp_pb} "
          f"common(b_follow,b_priv)={cp_pf} tails_first=({tail_a[0]},{tail_b[0]},{tail_c[0]})")

    base_flags = [
        "--model", args.model, "--serve",
        "--spec", "0", "--adapt-swaps", "0", "--short-read", "0",
        "--prefill-cpu-share", "0",
        "--prefill", str(args.prefill),
        "--max-context", str(args.max_context),
        "--vram-reserve-mib", str(args.vram_reserve_mib),
        "--prompt-cache", "16",
        "--prompt-cache-root", str(args.cut_len),
        "--prompt-cache-every", str(args.cut_len),
    ]
    if not from_vocab:
        base_flags += ["--turn-token", str(turn_tok)]
    common = [args.engine, *set_args(base_flags, extra)]

    with tempfile.TemporaryDirectory(prefix="basalt_cow_lend_regrow_") as tmp:
        tmp_dir = Path(tmp)

        # Phase 1: Multi-slot elastic-KV + COW engine with live VRAM budget control.
        hog = VramHog()
        eng_log = tmp_dir / "serve.log"
        eng = Engine(set_args(common, ["--max-running", "3"]), eng_log)
        try:
            full_slots = int(eng.info.get("expert_slots", "0"))
            full_cache_mib = int(eng.info.get("expert_cache_mib", "0"))
            slots0, total_cells, live0, exp_mib0, kv_mib0 = eng.xmap_slots()
            print(f"step 0 (init):       expert_slots={full_slots} live_slots={live0} "
                  f"xmap_vram={slots0}/{total_cells} expert_mib={exp_mib0} kv_mib={kv_mib0} "
                  f"expert_cache_mib={full_cache_mib}")
            if full_slots <= 0 or slots0 <= 0:
                raise RuntimeError(f"expected positive expert_slots, got info={eng.info} xmap={slots0}/{total_cells}")

            # Step 1: Share read-only prefix checkpoint at prefix_len between Slot 0 and Slot 1.
            got_a1, reused_a1 = eng.turn(0, prompt_a1, args.tokens)
            _, _, live_a1, _, _ = eng.xmap_slots()
            got_b1, reused_b1 = eng.turn(1, prompt_b1, args.tokens)
            slots1, _, live1, exp_mib1, kv_mib1 = eng.xmap_slots()
            print(f"step 1 (COW share):  slot0_reused={reused_a1} slot1_reused={reused_b1} "
                  f"(expected {args.prefix_len}) live_slots={live_a1}->{live1}/{full_slots} "
                  f"xmap_vram={slots1}/{total_cells} expert_mib={exp_mib1} kv_mib={kv_mib1}")
            if reused_b1 != args.prefix_len:
                raise RuntimeError(
                    f"expected Slot 1 to share turn checkpoint at {args.prefix_len} tokens, got REUSED={reused_b1}")

            # Step 2: Constrain free VRAM near reserve and grow Slot 2 so segmented arena lends tail segments.
            free_b, _ = hog.mem_info()
            target_free_b = (args.vram_reserve_mib + 64) << 20
            slab_mib = max(0, int((free_b - target_free_b) >> 20))
            if slab_mib > 0:
                hog.alloc_mib(slab_mib)
            _, _ = eng.turn(2, pressure_prompt, 4)
            slots2, _, live2, exp_mib2, kv_mib2 = eng.xmap_slots()
            eng.log.flush()
            moves2 = CACHE_MOVE_RE.findall(eng_log.read_text(errors="replace"))
            live_after_lend = int(moves2[-1][1]) if moves2 else live2
            print(f"step 2 (lend):       slab={slab_mib} MiB live_slots={live_after_lend}/{full_slots} "
                  f"xmap_vram={slots2}/{total_cells} expert_mib={exp_mib2} kv_mib={kv_mib2} "
                  f"cache_moves={moves2[-3:]}")
            if live_after_lend >= live1 and live2 >= live1:
                raise RuntimeError(
                    f"expected segmented arena to lend slots below Step 1 ({live1}) under pressure, "
                    f"stayed at {live_after_lend}/{full_slots}")

            # Step 3: Privatize Slot 1 at cut_len while Slot 0 still owns the read-only prefix.
            got_b_priv, reused_b_priv = eng.turn(1, prompt_b_priv, args.tokens)
            slots3, _, live3, exp_mib3, kv_mib3 = eng.xmap_slots()
            # Use live3 from INFO cards= (exact active slots during Step 3 decode, excluding any transient
            # prompt-path loan that returned before decode started).
            live_after_priv = live3
            print(f"step 3 (privatize):  slot1_reused={reused_b_priv} (expected {args.cut_len}) "
                  f"live_slots={live_after_priv}/{full_slots} xmap_vram={slots3}/{total_cells} "
                  f"expert_mib={exp_mib3} kv_mib={kv_mib3}")
            if reused_b_priv != args.cut_len:
                raise RuntimeError(f"expected Slot 1 rewind/privatize at {args.cut_len}, got REUSED={reused_b_priv}")

            # Step 4a: Constrained regrow attempt (tighten VRAM slab before trimming Slot 2 so free VRAM stays
            # below vram_reserve_mib + pool headroom even after Slot 2 releases its KV delta, keeping >= 256 MiB
            # raw CUDA free headroom so the 32-token trim turn cannot OOM).
            free_4a, _ = hog.mem_info()
            kv_delta_mib = max(0, kv_mib3 - kv_mib1) if (kv_mib3 >= 0 and kv_mib1 >= 0) else 0
            tight_target_mib = max(256, args.vram_reserve_mib - min(kv_delta_mib, max(0, args.vram_reserve_mib - 256)))
            extra_slab = max(0, int((free_4a - (tight_target_mib << 20)) >> 20))
            if extra_slab > 0:
                hog.alloc_mib(extra_slab)
            _, _ = eng.turn(2, short_prompt, 1)
            slots4a, _, live4a, exp_mib4a, kv_mib4a = eng.xmap_slots()
            print(f"step 4a (tight):     extra_slab={extra_slab} MiB (kv_delta={kv_delta_mib} MiB) "
                  f"live_slots={live4a}/{full_slots} xmap_vram={slots4a}/{total_cells} "
                  f"expert_mib={exp_mib4a} kv_mib={kv_mib4a}")
            if live4a >= live1:
                raise RuntimeError(f"expected constrained regrow to stay below Step 1 ({live1}), got {live4a}")

            # Step 4b: Release the VRAM constraint and retry regrow. Full-resident packs with free VRAM above
            # reserve must regrow all the way to full_slots; VRAM-bound offloaded packs (where live KV + graphs
            # sit right at vram_reserve_mib) must reclaim the slots freed by trimming Slot 2 (live4b > live4a).
            hog.free_all()
            _, _ = eng.turn(2, short_prompt[:8], 1)
            slots4b, _, live4b, exp_mib4b, kv_mib4b = eng.xmap_slots()
            eng.log.flush()
            log_text = eng_log.read_text(errors="replace")
            whole = WHOLE_AGAIN_RE.findall(log_text)
            expect_full = slab_mib > 0 and live1 == full_slots
            print(f"step 4b (retry):     live_slots={live4b}/{full_slots} xmap_vram={slots4b}/{total_cells} "
                  f"expert_mib={exp_mib4b} kv_mib={kv_mib4b} whole_again={whole} expect_full={expect_full}")
            if live4b <= live4a:
                raise RuntimeError(
                    f"expected deferred retry regrow to reclaim slots above Step 4a ({live4a}), got {live4b}")
            if expect_full and (live4b != full_slots or slots4b != slots0):
                raise RuntimeError(
                    f"expected full usable slots ({full_slots}, xmap {slots0}) after retry regrow, "
                    f"got {live4b} (xmap {slots4b})")

            # Step 5: Decode BOTH Slot 0 (original prefix owner) and Slot 1 (privatized) after regrow.
            got_a2, reused_a2 = eng.turn(0, prompt_a2, args.tokens)
            _, _, live_a2, _, _ = eng.xmap_slots()
            got_b_follow, reused_b_follow = eng.turn(1, prompt_b_follow, args.tokens)
            slots5, _, live5, exp_mib5, kv_mib5 = eng.xmap_slots()
            print(f"step 5 (decode):     slot0_reused={reused_a2} slot1_reused={reused_b_follow} "
                  f"(expected =={args.prefix_len} and =={priv_turn_len}) "
                  f"live_slots={live_a2}->{live5}/{full_slots} xmap_vram={slots5}/{total_cells} "
                  f"expert_mib={exp_mib5} kv_mib={kv_mib5}")
            if reused_a2 != args.prefix_len:
                raise RuntimeError(f"Slot 0 lost its prefix checkpoint KV: REUSED={reused_a2} != {args.prefix_len}")
            if reused_b_follow != priv_turn_len:
                raise RuntimeError(
                    f"Slot 1 lost its privatized checkpoint KV: REUSED={reused_b_follow} != {priv_turn_len}")

            # Step 5b: Exercise a concurrent two-slot decode wave on both surviving slots.
            pair_toks, pair_reused = eng.run_pair([
                (0, prompt_a2 + got_a2 + short_prompt[:8]),
                (1, prompt_b_follow + got_b_follow + short_prompt[8:16]),
            ], 4)
            print(f"step 5b (batched):   slot0_reused={pair_reused[0]} len={len(pair_toks[0])} "
                  f"slot1_reused={pair_reused[1]} len={len(pair_toks[1])}")
            if not pair_toks[0] or not pair_toks[1]:
                raise RuntimeError("batched follow-up produced no tokens for a surviving slot")
            if pair_reused[0] < len(prompt_a2) or pair_reused[1] < len(prompt_b_follow):
                raise RuntimeError(f"batched follow-up lost live KV: {pair_reused}")
            eng.log.flush()
            bad = BAD_LOG.findall(eng_log.read_text(errors="replace"))
            if bad:
                raise RuntimeError(f"unexpected GPU/engine error in log: {bad}")
        finally:
            eng.stop()
            hog.close()

        # Phase 2: Isolated single-slot references (`--max-running 1`) with matched `--expert-cache` counts so
        # GPU-vs-CPU expert residency matches the exact residency active in each multi-slot decode step.
        def run_ref(tag: str, slots: int, prompts: list[list[int]]) -> list[tuple[list[int], int]]:
            ref_eng = Engine(
                set_args(common, ["--max-running", "1", "--vram-reserve-mib", "512", "--expert-cache", str(slots)]),
                tmp_dir / f"ref_{tag}.log")
            try:
                return [ref_eng.turn(0, p, args.tokens) for p in prompts]
            finally:
                ref_eng.stop()

        if live_a1 == live_a2:
            [(ref_a1, _), (ref_a2, ref_a2_reused)] = run_ref("a", live_a1, [prompt_a1, prompt_a2])
        else:
            [(ref_a1, _)] = run_ref("a1", live_a1, [prompt_a1])
            [(ref_a2, ref_a2_reused)] = run_ref("a2", live_a2, [prompt_a2])

        if live1 == live5:
            [(ref_b1, _), (ref_b_follow_full, ref_bf_reused)] = run_ref("b", live1, [prompt_b1, prompt_b_follow])
        else:
            [(ref_b1, _)] = run_ref("b1", live1, [prompt_b1])
            [(ref_b_follow_full, ref_bf_reused)] = run_ref("b_follow", live5, [prompt_b_follow])

        [(ref_b_priv, ref_bp_reused)] = run_ref("priv", live_after_priv, [prompt_b_priv])

        print(f"references captured: slots(a1={live_a1},b1={live1},priv={live_after_priv},a2={live_a2},bf={live5}) "
              f"a1={len(ref_a1)} a2={len(ref_a2)} (reused={ref_a2_reused}) "
              f"b1={len(ref_b1)} b_priv={len(ref_b_priv)} (reused={ref_bp_reused}) "
              f"b_follow={len(ref_b_follow_full)} (reused={ref_bf_reused}) tok")

        ok_a1 = got_a1 == ref_a1
        ok_b1 = got_b1 == ref_b1
        ok_b_priv = got_b_priv == ref_b_priv
        ok0 = got_a2 == ref_a2
        ok1 = got_b_follow == ref_b_follow_full
        print(f"parity:              a1={'IDENTICAL' if ok_a1 else 'DIFFERS'} "
              f"b1={'IDENTICAL' if ok_b1 else 'DIFFERS'} "
              f"b_priv={'IDENTICAL' if ok_b_priv else 'DIFFERS'} "
              f"slot0={'IDENTICAL' if ok0 else 'DIFFERS'} "
              f"slot1={'IDENTICAL' if ok1 else 'DIFFERS'}")
        for name, got, ref in (
            ("a1", got_a1, ref_a1),
            ("b1", got_b1, ref_b1),
            ("b_priv", got_b_priv, ref_b_priv),
            ("slot0(a2)", got_a2, ref_a2),
            ("slot1(b_follow)", got_b_follow, ref_b_follow_full),
        ):
            if not got or not ref:
                raise RuntimeError(f"{name}: missing sampled tokens (batch={len(got)}, reference={len(ref)})")
            print(f"sampled {name}: n={len(got)} first4={got[:4]} reference_first4={ref[:4]}")
            if got != ref:
                first = common_prefix_len(got, ref)
                lo = max(0, first - 2)
                print(f"  {name} first_diff={first} got[{lo}:{first + 6}]={got[lo:first + 6]} "
                      f"ref[{lo}:{first + 6}]={ref[lo:first + 6]}")
        if not (ok_a1 and ok_b1 and ok_b_priv and ok0 and ok1):
            print("cow_lend_regrow_test: FAIL")
            return 1

    print("cow_lend_regrow_test: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
