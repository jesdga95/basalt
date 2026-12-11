"""Requests decoding together in the engine's batch slots (--max-running N).

A fake engine script speaking GEN / BGEN / BT / BDONE / BADM / BSTOP runs behind the real ProcessEngine and Service."""
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve.engine.process import ProcessEngine
from serve.handler import serve
from serve.prompt import REPLY_KEY
from serve.service import Service
from serve.util.text import ByteTokenizer

# The fake engine: one token every STEP seconds per active slot (a "window" serves every active slot at once);
# GEN (solo) streams T lines; BGEN reads the prompt (one T line, DONE), answers BADM and continues in the slot.
# A window gives a slot up to MULTI tokens in ONE line, `BT <slot> <id> [<id> ..]`.
# Every reply is the bytes of "ok, done." then <|im_end|> (ByteTokenizer: 257). A request with logprobs=K gets a
# P line ahead of each T line (BP <slot> ahead of a BT line): the pick at -0.25, then K alternatives.
FAKE_BATCH = r'''import os, queue, sys, threading, time
_out_lock = threading.Lock()
def print(*a, end="\n", sep=" ", flush=False, file=None):
    out = sys.stdout if file is None else file
    with _out_lock:
        out.write(sep.join(str(x) for x in a) + end)
        if flush:
            out.flush()
args = sys.argv[1:]
slots = int(args[args.index("--max-running") + 1]) if "--max-running" in args else 0
fit = int(args[args.index("--fit") + 1]) if "--fit" in args else slots
fail = "--fail-window" in args        # the first window over two slots fails
ready = int(args[args.index("--ready") + 1]) if "--ready" in args else 4096
side = int(args[args.index("--side") + 1]) if "--side" in args else 0     # the side slot's context (the last slot)
MULTI = int(args[args.index("--multi") + 1]) if "--multi" in args else 3
nopp = "--nopp" in args               # no PP lines while a prompt is read: a read beside the windows reports none
bwait = int(args[args.index("--bwait") + 1]) if "--bwait" in args else 0   # admissions beside a running slot answered BWAIT
STEP = 0.02
s0 = "--slot0solo" in args           # slot 0 is the solo session: GEN copies the best slot's conversation over slot 0
CH = 4096 if s0 else 32
sstore = {}                           # slot -> the stream its storage holds (s0 only)
pms = "--pms" in args                 # a run that extends an earlier prompt re-reads next to nothing (0.4 ms), else 500 ms
seen = []                             # prompts (as id lists) of earlier runs
keep = "--reuse" in args              # a conversation cache: a prompt reuses the longest start some earlier stream had
share_head = "--share-head" in args   # PMATCH reports the head a conversation shares with a prompt it does not continue
held = []                             # streams (prompt + tokens read so far) of earlier requests
def lcp(a, b):
    k = 0
    while k < min(len(a), len(b)) and a[k] == b[k]:
        k += 1
    return k
lines, stop = queue.Queue(), threading.Event()
SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>", "<|video_pad|>"]
def tok(text):             # the engine's tokenizer: one id per UTF-8 byte, the specials as ids >= 256
    out, i = [], 0
    while i < len(text):
        for k, sp in enumerate(SPECIALS):
            if text.startswith(sp, i):
                out.append(256 + k)
                i += len(sp)
                break
        else:
            out.extend(text[i].encode("utf-8"))
            i += 1
    return out
prompts, hseq = {}, 0   # the prompts held by handle
def hold(pids):         # the input thread answers a prompt as soon as it is in, as the engine does
    global hseq
    hseq += 1
    prompts[hseq] = pids
    print(f"PROMPT {hseq} {len(pids)}", flush=True)
def reader():
    rd = sys.stdin.buffer
    while True:
        raw = rd.readline()
        if not raw:
            break
        l = raw.decode().strip()
        if l == "STOP":
            stop.set()
            continue
        if l.startswith("PROMPT "):                # PROMPT <nbytes> [plain=..] and the text after the line: held at once
            hold(tok(rd.read(int(l.split()[1])).decode()))
            continue
        if l.startswith("PROMPTI"):
            w = l.split()
            hold([int(x) for x in w[-1].split(",")] if len(w) > 1 and w[-1] != "img" else [])
            continue
        lines.put(l)
    lines.put(None)
threading.Thread(target=reader, daemon=True).start()
sideinfo = (f" slot_contexts={','.join([str(ready)] * (fit - 1) + [str(min(side, ready))])}"
            f" side_slot={fit - 1} side_context={min(side, ready)}") if side and fit >= 2 else ""
print("INFO engine=0.0.1" + (" text_prompt=1" if fit >= 2 else "") + (f" batch_slots={fit}" if fit >= 2 else "") + sideinfo +
      (" slot_cache=1" if "--slotcache" in args else "") + (" slot0_solo=1" if s0 else "") +
      (" solo_any_slot=1" if s0 and "--soloany" in args else "") + (" continuous=1" if "--continuous" in args else ""), flush=True)
print(f"READY {ready} stop", flush=True)
LONG = list(b"LONGREPLY")
def reply(ids):            # the rest of the reply after what the prompt already ends with (a request continued)
    ids = [int(x) for x in ids]
    long_one = any(ids[i:i + len(LONG)] == LONG for i in range(len(ids)))
    R = list(b"ok, " + b"la " * 15 + b"done." if long_one else b"ok, done.") + [257]
    k = max(k for k in range(len(R)) if k == 0 or ids[-k:] == R[:k])
    return R[k:]
active = {}          # slot -> [tokens left, max_new, produced, the prompt's ids, every token it will answer]
held_slot = {}       # slot -> the ids its idle conversation holds
def match(b, ids):   # what a slot's idle conversation continues of a prompt: its whole stream when that starts the
    # prompt, else 0 - a shared head alone is another conversation, as the engine reports it
    h = held_slot.get(b, [])
    if h and len(h) < len(ids) and ids[:len(h)] == h:
        return len(h)
    if share_head:              # unless asked: the head it shares, a conversation that holds more than the prompt covers
        k = lcp(h, ids)
        return k if 0 < k < len(ids) - 1 and k < len(h) else 0
    return 0
lp_top = {}          # slot (None: solo) -> the request's logprobs=K
def lp_fields(t, k):
    return f"{t} -0.25" + "".join(f" {t if i == 0 else 32 + i}:{-0.25 - 2 * i}" for i in range(k))
stopped = set()      # BSTOPped slots: they end "cancel"
wins = {}            # slot -> its windows so far (--windows: BDONE and DONE say how many windows the run took)
def window():        # one batch window: every active slot one token
    if fail and len(active) >= 2:     # as the engine: the reason on stdout, then exit code 1
        print("ERR verify batch: layer 34 never rang (graph finished)", flush=True)
        sys.stdout.flush()
        os._exit(1)                       # (the reader thread holds stdin: a normal exit would abort)
    for b in sorted(active):
        left, max_new, produced = active[b][:3]
        got = []
        while True:
            t = left.pop(0) if left else 257
            produced += 1
            got.append(t)
            if t == 257 or produced >= max_new or len(got) >= MULTI:
                break
        if lp_top.get(b) is not None:
            for t2 in got:
                print(f"BP {b} " + lp_fields(t2, lp_top[b]), flush=True)
        print(f"BT {b} " + " ".join(map(str, got)), flush=True)
        wins[b] = wins.get(b, 0) + 1
        if t == 257 or produced >= max_new:
            fin = 'stop' if t == 257 else 'cancel' if b in stopped else 'length'
            stopped.discard(b)
            counts = f" {b + 3} {10 * (b + 1)}" if "--bdone-drafts" in args else ""   # accepted, offered
            if "--draft-counts" in args:      # as the engine: the slot's own windows (not the admission's token)
                counts = f" {produced - 1} {2 * (produced - 1)}"
            if "--windows" in args:
                counts = (counts or " 0 0") + f" {wins.get(b, 0)}"
            wins.pop(b, None)
            print(f"BDONE {b} {produced} {fin} 1.0{counts}", flush=True)
            held_slot[b] = active[b][3] + active[b][4][:produced][:-1]
            del active[b]
        else:
            active[b][:3] = [left, max_new, produced]
log = open(args[args.index("--log") + 1], "a") if "--log" in args else None
while True:
    try:
        line = lines.get(timeout=STEP if active else None)
    except queue.Empty:
        line = ""
    if line is None or line == "QUIT":
        break
    if line.startswith("BYIELD "):
        continue                              # too late: the read it was for has ended
    if line == "STATS":
        continue                              # the console's figures: this stub sends none
    if line.startswith("BSTOP "):
        b = int(line.split()[1])
        if b in active:
            active[b][1] = 0
            stopped.add(b)
        continue
    if line.startswith("PFREE "):
        prompts.pop(int(line.split()[1]), None)
        if log:
            open(args[args.index("--log") + 1] + ".free", "a").write("PFREE\n")
        continue
    if line.startswith("PMATCH "):
        pids = prompts[int(line.split()[1])]
        pairs = " ".join(f"{match(b, pids)}:{len(held_slot.get(b, []))}" for b in range(fit))
        print(f"PMATCH {line.split()[1]} {pairs}".rstrip(), flush=True)
        continue
    if line.startswith(("GEN ", "BGEN ", "SGEN ")):
        f = line.split()
        slot = int(f[1]) if f[0] in ("BGEN", "SGEN") else None
        max_new = int(f[2] if slot is not None else f[1])
        bslot = slot if f[0] == "BGEN" else None      # SGEN: a solo run on that slot's own state
        ids = f[-1].split(",")
        if f[-1].startswith("#"):                 # a held prompt, then the ids this run adds after it
            hh, _, more = f[-1][1:].partition("+")
            ids = [str(x) for x in prompts[int(hh)]] + [x for x in more.split(",") if x]
        if slot is not None:
            held_slot.pop(slot, None)             # the run overwrites what the slot held
        lp = next((int(x[9:]) for x in f if x.startswith("logprobs=")), None)
        lp_top[None] = lp
        if bslot is not None:
            lp_top[bslot] = lp
        if lp is not None and bytes(int(x) & 255 for x in ids).find(b"PIPELINED") >= 0:   # as a layer-split engine
            print("ERR sampling logprobs: pipelined batch groups are not supported", flush=True)
            continue
        if bslot is not None and bwait > 0 and active:   # no KV room beside the running slots: nothing ran
            bwait -= 1
            if log:
                log.write(f"BWAIT {slot}\n"); log.flush()
            print(f"BWAIT {slot}", flush=True)
            continue
        if side and slot is not None and slot == fit - 1 and len(ids) + max_new + 8 > min(side, ready):   # as the engine
            print(f"ERR prompt ({len(ids)} tokens) + max_new ({max_new}) exceeds slot {slot}'s context ({min(side, ready)})", flush=True)
            continue
        if bytes(int(x) & 255 for x in ids).find(b"REFUSEME") >= 0:   # refused up front, then idle (no DONE)
            print("ERR refused: images are not enabled", flush=True)
            continue
        if log:
            log.write(f"{f[0]} {slot} {len(ids)} {max(len(active), 0)}\n"); log.flush()
        toks = reply(ids)
        reused = min(max([lcp([int(x) for x in ids], h) for h in held], default=0), len(ids) - 1) if keep else 0
        if s0:
            src = [sstore.get(slot, [])] if slot is not None else list(sstore.values())
            reused = min(max([lcp([int(x) for x in ids], h) for h in src], default=0), len(ids) - 1)
        stop.clear()
        # the prompt read: CH tokens a chunk, a PP line each; a BYIELD <s> gives way at a chunk boundary
        given = None
        for q in range(CH * (reused // CH + 1) if s0 else CH, len(ids) - 1, CH):
            time.sleep(STEP / 2)
            if not nopp:
                print(f"PP {q} {len(ids)} 1 1", flush=True)
            held = []
            while True:
                try:
                    l2 = lines.get_nowait()
                except queue.Empty:
                    break
                if l2 and l2.startswith("BYIELD "):
                    ys = int(l2.split()[1])
                    if len(ids) - 1 - q > CH and (slot is None or ys == slot) and given is None:
                        given = (ys, q)
                else:
                    held.append(l2)
            for l2 in held:
                lines.put(l2)
            if given:
                break
            if active and (q // CH) % 4 == 0:     # the slots decode between the prompt's chunks (as the engine)
                window()
        if given:
            if log:
                log.write(f"YIELD {given[0]} {given[1]}\n"); log.flush()
            if slot is not None:
                held_slot[slot] = [int(x) for x in ids][:given[1]]     # the part read so far stays in the slot
            print(f"YIELDED {given[0]} {given[1]}", flush=True)
            print(f"DONE 0 {len(ids)} 5.0 0.0 cancel 0 0 0", flush=True)
            if bslot is not None:
                print(f"BADM {slot} 0", flush=True)
            continue
        n = 1 if bslot is not None else max_new
        out = 0
        for t in toks[:n]:
            if stop.is_set():
                break
            if lp is not None:
                print("P " + lp_fields(t, lp), flush=True)
            print(f"T {t}", flush=True)
            out += 1
            time.sleep(STEP)
        fin = "stop" if out and toks[out - 1] == 257 else ("cancel" if stop.is_set() else "length")
        dc = f"{out} {2 * out}" if "--draft-counts" in args and bslot is None else "0 0"   # a solo run drafts
        mine_ids = [int(x) for x in ids]
        pm = (0.4 if any(mine_ids[:len(h)] == h for h in seen) else 500.0) if pms else 5.0
        seen.append(mine_ids)
        win = f" 0 0 0 0 0.0 {len(ids) - reused} 0 {-(-out // MULTI)}" if "--windows" in args else ""   # a solo window keeps MULTI
        print(f"DONE {out} {len(ids)} {pm} {out * STEP * 1000:.1f} {fin} {dc} {reused}{win}", flush=True)
        if slot is not None and bslot is None:         # a solo run in a slot keeps its conversation there
            held_slot[slot] = [int(x) for x in ids] + toks[:out][:-1]
        if s0:
            sstore[0 if slot is None else slot] = [int(x) for x in ids] + toks[:-1]
        if keep:
            mine = [int(x) for x in ids] + toks[:out]
            held[:] = [h for h in held if mine[:len(h)] != h] + [mine]
        if bslot is not None:
            cont = fin == "length" and max_new > 1
            if cont:
                active[slot] = [toks[1:], max_new, 1, [int(x) for x in ids], toks]
            else:
                held_slot[slot] = [int(x) for x in ids] + toks[:out][:-1]
            print(f"BADM {slot} {1 if cont else 0}", flush=True)
        continue
    if line:
        print("ERR unknown " + line[:20], flush=True)
        continue
    window()
sys.stdout.flush()
os._exit(0)
'''


class PickSlot(unittest.TestCase):
    def engine(self, n):
        e = ProcessEngine("missing-executable", [], lazy=True)
        e.batch = n
        e.slot_order = list(range(n))
        e.slot_busy = [False] * n
        e.slot_held = [0] * n
        e.slot_used = [0.0] * n
        e.slot_epoch = [0] * n
        e.slot_owner = {}
        e.slot_thread = [None] * n
        return e

    def hold(self, e, held):
        """The slots' idle conversations (id lists): what the engine holds, and what it would say each covers of a prompt."""
        self.held = held
        e.slot_held = [len(h) for h in held]

    def pick(self, e, prompt, session=None):
        meet = [len(h) if h and len(h) < len(prompt) and prompt[:len(h)] == h else 0 for h in self.held]
        return e.pick_slot(meet, len(prompt), session)

    def test_the_slot_that_holds_the_conversation(self):
        e = self.engine(3)
        self.hold(e, [[1, 2, 3], [], [1, 2, 3, 4, 5]])
        e.slot_used = [5.0, 0.0, 9.0]
        self.assertEqual(self.pick(e, [1, 2, 3, 4, 5, 6]), 2)       # the longest held start
        self.assertEqual(self.pick(e, [1, 2, 3, 9]), 0)
        self.assertEqual(self.pick(e, [7, 8]), 1)                    # no match: the empty slot first
        e.slot_busy[1] = True
        self.assertEqual(self.pick(e, [7, 8]), 0)                    # then the one used longest ago
        e.slot_busy = [True] * 3
        self.assertIsNone(self.pick(e, [7, 8]))
        e.slot_busy = [False] * 3
        self.assertEqual(self.pick(e, [1, 2, 3]), 1)                 # a held prompt is never the WHOLE prompt

    def test_a_partial_match_does_not_outrank_a_slot_that_holds_nothing(self):
        e = self.engine(2)
        e.slot_held = [4000, 0]                     # slot 0 holds a large idle conversation, slot 1 holds nothing
        e.slot_used = [0.0, 5.0]
        prompt = [1, 2, 3] + [9] * 37
        self.assertEqual(e.pick_slot([3, 0], len(prompt)), 1)        # 3 of its 40 tokens: a shared head, not a continuation
        self.assertEqual(e.pick_slot([4000, 0], 4040), 0)            # all 4000: the conversation's own slot
        self.assertEqual(e.pick_slot([3, 0], len(prompt), "s"), 1)   # and the session's own slot does not change that

    def test_a_long_shared_head_goes_to_the_slot_that_holds_it(self):
        e = self.engine(3)
        e.slot_held = [7000, 0, 6900]               # slots 0 and 2 hold chats that start with the same system prompt
        e.slot_used = [5.0, 0.0, 1.0]
        self.assertEqual(e.pick_slot([6700, 0, 6700], 6750), 2)     # its checkpoint, not the empty slot; the older chat first
        self.assertEqual(e.pick_slot([6700, 0, 0], 6750), 0)
        self.assertEqual(e.pick_slot([1000, 0, 0], 1050), 1)        # below the minimum: the empty slot keeps slot 0's chat
        self.assertEqual(e.pick_slot([7000, 0, 6700], 7050), 0)     # a continuation still outranks a shared head
        # A live session-owned slot holding another conversation is not clobbered by a shared head when an unowned slot is free.
        e.claim_slot(0, "s1")
        self.assertEqual(e.pick_slot([6700, 0, 0], 6750, "s1"), 1)

    def test_a_cancelled_slot_reuses_its_checkpoint(self):
        e = self.engine(3)
        e.slot_held = [400, 0, 400]                 # below SHARED_HEAD_MIN: slot 0 ended cancelled, slot 2 ended normally
        e.slot_cancelled = [True, False, False]
        e.slot_used = [5.0, 0.0, 1.0]
        self.assertEqual(e.pick_slot([350, 0, 0], 380), 0)          # cancelled slot reuses its checkpoint even below 1024
        self.assertEqual(e.pick_slot([0, 0, 350], 380), 1)          # live non-cancelled slot below 1024 is still protected
        # On a tie at >= SHARED_HEAD_MIN, a cancelled slot is reused ahead of a live idle slot.
        e.slot_held = [7000, 0, 7000]
        e.slot_cancelled = [True, False, False]
        e.slot_used = [5.0, 0.0, 1.0]
        self.assertEqual(e.pick_slot([6700, 0, 6700], 6750), 0)
        # Session-owned cancelled slot is reused ahead of an unowned empty slot (both below and above SHARED_HEAD_MIN).
        e.claim_slot(0, "s1")
        e.slot_held = [400, 0, 0]
        e.slot_cancelled = [True, False, False]
        self.assertEqual(e.pick_slot([350, 0, 0], 380, "s1"), 0)
        e.slot_held = [7000, 0, 0]
        self.assertEqual(e.pick_slot([6700, 0, 0], 6750, "s1"), 0)
        # Non-cancelled early BSTOP (e.g. stop string or budget wrap-up) must not flag the slot as cancelled.
        e.slot_cancelled = [False, False, False]
        e._hold(0, 400, cancelled=False)
        self.assertFalse(e.slot_cancelled[0])


class PickSlotWithSide(unittest.TestCase):
    def engine(self, n, side):
        e = ProcessEngine("missing-executable", [], lazy=True)
        e.batch, e.side_slot = n, side
        e.slot_order = list(range(n))
        e.slot_busy = [False] * n
        e.slot_held = [0] * n
        e.slot_used = [0.0] * n
        e.slot_owner = {}
        return e

    def test_an_ordinary_request_never_gets_the_side_slot(self):
        e = self.engine(3, 2)
        e.slot_held = [3, 0, 5]                                  # the side slot holds the longest start: still not its
        self.assertEqual(e.pick_slot([3, 0, 5], 6), 0)
        e.slot_busy[0] = True
        self.assertEqual(e.pick_slot([0, 0, 0], 8), 1)
        e.slot_busy[1] = True
        self.assertIsNone(e.pick_slot([0, 0, 0], 8))                 # both conversation slots busy: it waits, the side slot idle
        self.assertEqual(e.main_slots(), [0, 1])

    def test_a_side_call_takes_only_the_side_slot(self):
        e = self.engine(3, 2)
        self.assertEqual(e.pick_slot([7, 8], 8, side=True), 2)
        e.slot_busy[2] = True
        self.assertIsNone(e.pick_slot([7, 8], 8, side=True))         # busy: it waits; the conversation slots are not offered
        e.slot_busy[2] = False
        e.side_slot = None                                        # an engine without one
        self.assertIsNone(e.pick_slot([7, 8], 8, side=True))

    def test_the_side_call_fits_or_falls_back(self):
        e = self.engine(3, 2)
        e.max_context, e.slot_ctx = 4096, (4096, 4096, 1024)
        self.assertEqual(e._route_side(list(range(100)), 50, {"cache_slot": "side"}, False), (True, 50))
        self.assertEqual(e._route_side(list(range(100)), 2000, {"cache_slot": "side"}, False), (False, 2000))   # answer too long
        self.assertEqual(e._route_side(list(range(100)), 2000, {"cache_slot": "side"}, True), (True, 1024 - 8 - 100))   # a cap: cut to the room
        self.assertEqual(e._route_side(list(range(1100)), 5, {"cache_slot": "side"}, True), (False, 5))          # prompt too long
        self.assertEqual(e._route_side(list(range(100)), 50, {}, False), (False, 50))                           # not asked
        self.assertEqual(e._route_side(list(range(100)), 50, {"cache_slot": "main"}, False), (False, 50))
        e.side_slot = None
        self.assertEqual(e._route_side(list(range(100)), 50, {"cache_slot": "side"}, False), (False, 50))


class ParallelService(unittest.TestCase):
    """The real ProcessEngine and Service over HTTP, the fake engine behind them."""

    def start(self, slots, fit=None, slot_cache=False, fail=False, ready=None, multi=None, drafts=False, counts=False,
              nopp=False, reuse=False, slot0_solo=False, solo_any=False, pms=False, windows=False, bwait=0,
              continuous=False, share_head=False, side=0):
        self.tmp = tempfile.TemporaryDirectory()
        script = Path(self.tmp.name) / "fake_engine.py"
        script.write_text(FAKE_BATCH, encoding="utf-8")
        self.log = Path(self.tmp.name) / "requests.log"
        real = subprocess.Popen
        extra = ["--max-running", str(slots)] + (["--fit", str(fit)] if fit is not None else []) + ["--log", str(self.log)]
        extra += ["--slotcache"] if slot_cache else []
        extra += ["--fail-window"] if fail else []
        extra += ["--bdone-drafts"] if drafts else []
        extra += ["--draft-counts"] if counts else []
        extra += ["--ready", str(ready)] if ready else []
        extra += ["--multi", str(multi)] if multi else []
        extra += ["--nopp"] if nopp else []
        extra += ["--reuse"] if reuse else []
        extra += ["--slot0solo"] if slot0_solo else []
        extra += ["--soloany"] if solo_any else []
        extra += ["--pms"] if pms else []
        extra += ["--windows"] if windows else []
        extra += ["--bwait", str(bwait)] if bwait else []
        extra += ["--continuous"] if continuous else []
        extra += ["--side", str(side)] if side else []
        extra += ["--share-head"] if share_head else []
        with mock.patch.object(subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            self.engine = ProcessEngine("basalt", extra)
        tok = ByteTokenizer()
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        if getattr(self, "httpd", None):
            self.httpd.shutdown()
            self.httpd.server_close()
        if getattr(self, "engine", None):
            self.engine.unload()
        if getattr(self, "tmp", None):
            self.tmp.cleanup()

    def chat(self, text, max_tokens=64, **extra):
        body = {"model": "basalt", "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, "reasoning_effort": "none",
                **extra}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode())

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=10) as r:
            return json.loads(r.read().decode())

    def test_the_engine_tokenizes_the_text_once_and_the_prompt_is_freed(self):
        self.start(2)
        self.assertEqual(self.chat("hello")["choices"][0]["message"]["content"], "ok, done.")
        freed = Path(str(self.log) + ".free")
        deadline = time.time() + 10
        while not freed.exists() and time.time() < deadline:
            time.sleep(0.02)
        self.assertEqual(freed.read_text().split(), ["PFREE"])
        self.assertEqual([x.split()[0] for x in self.log.read_text().splitlines()], ["GEN"])

    def test_a_prompt_over_the_context_is_refused_before_the_stream_starts(self):
        self.start(2, ready=1024)
        for stream in (False, True):
            body = {"model": "basalt", "messages": [{"role": "user", "content": "long " * 1100}], "max_tokens": 16,
                    "stream": stream}
            req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with self.assertRaises(urllib.error.HTTPError) as cm:
                urllib.request.urlopen(req, timeout=30)
            self.assertEqual(cm.exception.code, 400)
            self.assertIn("request exceeds the context window", cm.exception.read().decode())

    def test_engine_reports_fewer_slots(self):
        self.start(4, fit=2)
        self.assertEqual(self.engine.batch, 2)
        self.assertEqual(self.get("/v1/status")["concurrency"]["serving"], 2)

    def test_engine_turns_batching_off(self):
        self.start(4, fit=0)
        self.assertEqual(self.engine.batch, 0)
        self.assertEqual(self.chat("hi")["choices"][0]["message"]["content"], "ok, done.")

    def test_concurrent_requests_share_the_slots(self):
        self.start(2)
        # the first one decodes long enough for the others to arrive while it runs (also on a busy PC)
        texts = ["first question LONGREPLY", "second question, longer", "a third one waits for a slot"]
        reply = {t: "ok, " + "la " * 15 + "done." if "LONGREPLY" in t else "ok, done." for t in texts}
        out, errors, seen = {}, [], []

        def go(t):
            try:
                out[t] = self.chat(t)
            except Exception as e:   # noqa: BLE001 - reported below
                errors.append(e)

        threads = [threading.Thread(target=go, args=(t,)) for t in texts]
        for th in threads:
            th.start()
            time.sleep(0.05)
        deadline = time.time() + 30
        while any(th.is_alive() for th in threads) and time.time() < deadline:
            m = self.get("/metrics")["live"]
            seen.append(m)
            time.sleep(0.01)
        for th in threads:
            th.join(30)
        self.assertEqual(errors, [])
        for t in texts:
            self.assertEqual(out[t]["choices"][0]["message"]["content"], reply[t])
        # /metrics showed the running requests, and one was admitted while another decoded in a slot (the fake logs
        # how many slots were active at each admission)
        self.assertTrue(any(m["state"] == "generating" for m in seen))
        admitted = [int(x.split()[3]) for x in self.log.read_text().splitlines() if x.startswith("BGEN")]
        self.assertIn(1, admitted)
        # every request recorded its own row; nothing is left running
        with self.svc.status_lock:
            self.assertEqual(len(self.svc.history), 3)
            self.assertEqual(self.svc.live_reqs, {})
            self.assertFalse(self.svc.status["busy"])
        self.assertEqual(sorted(r["output_tokens"] for r in self.svc.history),
                         sorted(len(reply[t]) + 1 for t in texts))
        # never more than two in the slots at once (the fake logs how many were active at each admission)
        active = [int(x.split()[3]) for x in self.log.read_text().splitlines() if x.startswith("BGEN")]
        self.assertTrue(all(a <= 1 for a in active), active)

    def race(self, first, second, delay=0.15, max_tokens=64):
        """`first` sent, `second` after `delay` seconds; -> {text: (reply, seconds it took)}"""
        res = {}

        def go(t):
            t0 = time.time()
            r = self.chat(t, max_tokens=max_tokens)
            res[t] = (r["choices"][0]["message"]["content"], time.time() - t0)
        a = threading.Thread(target=go, args=(first,))
        a.start()
        time.sleep(delay)
        go(second)
        a.join(30)
        return res

    def test_an_admission_without_kv_room_waits_for_a_slot_to_end(self):
        # BWAIT: the engine had no KV room for the second request beside the first; it asks again after the first's
        # BDONE and is served
        self.start(2, bwait=1)
        res = self.race("first question LONGREPLY", "second question")
        self.assertEqual(res["first question LONGREPLY"][0], "ok, " + "la " * 15 + "done.")
        self.assertEqual(res["second question"][0], "ok, done.")
        log = self.log.read_text().splitlines()
        self.assertIn("BWAIT", [x.split()[0] for x in log])
        self.assertEqual([x.split()[0] for x in log].count("BGEN"), 2, log)

    def test_a_request_without_kv_room_is_not_passed_by_a_newer_one(self):
        # BWAIT: the second request waits for room beside the first; the third, which arrives while it waits and finds a
        # free slot, goes after the second, not before it
        self.start(3, bwait=1)
        out = {}

        def go(t):
            out[t] = self.chat(t)["choices"][0]["message"]["content"]
        texts = ["first question LONGREPLY", "second", "third one, with a longer prompt"]
        threads = [threading.Thread(target=go, args=(t,)) for t in texts]
        for th in threads:
            th.start()
            time.sleep(0.15)
        for th in threads:
            th.join(30)
        self.assertEqual(out[texts[1]], "ok, done.")
        self.assertEqual(out[texts[2]], "ok, done.")
        log = self.log.read_text().splitlines()
        self.assertIn("BWAIT", [x.split()[0] for x in log])
        lens = [int(x.split()[2]) for x in log if x.startswith("BGEN")]
        self.assertEqual(len(lens), 3, log)
        self.assertLess(lens[1], lens[2], log)

    def test_a_long_prompt_gives_way_to_a_short_one(self):
        """A long solo prompt read gives way at a chunk boundary to a short request, then continues and is answered."""
        self.start(2)
        long_q, short_q = "long " * 600, "short"
        res = self.race(long_q, short_q)
        self.assertEqual(res[long_q][0], "ok, done.")
        self.assertEqual(res[short_q][0], "ok, done.")
        # the long read takes ~1 s (3,000 tokens, 32 a chunk, 10 ms a chunk): the short one did not wait for it
        self.assertLess(res[short_q][1], res[long_q][1] - 0.5, res)
        log = self.log.read_text().splitlines()
        self.assertTrue(any(x.startswith("YIELD ") for x in log), log)
        with self.svc.status_lock:
            self.assertEqual(len(self.svc.history), 2)
        self.assertFalse(any(self.engine.slot_busy))

    def test_an_admission_gives_way_too(self):
        """The same while another request decodes in a slot: the long one is being admitted, a short one waits."""
        self.start(3)
        bg = threading.Thread(target=lambda: self.chat("background", max_tokens=60))
        bg.start()
        time.sleep(0.05)
        long_q, short_q = "long " * 600, "short"
        res = self.race(long_q, short_q)
        bg.join(30)
        self.assertEqual(res[long_q][0], "ok, done.")
        self.assertLess(res[short_q][1], res[long_q][1] - 0.5, res)
        log = self.log.read_text().splitlines()
        self.assertTrue(any(x.startswith("YIELD ") for x in log), log)
        self.assertFalse(any(self.engine.slot_busy))

    def test_a_silent_admission_gives_way_without_progress_lines(self):
        """The engine reads a prompt beside the slots' windows and sends no progress line: a short request that
        arrives meanwhile still gets the engine at the next chunk boundary, and the long read finishes after it."""
        self.start(3, nopp=True)
        bg = threading.Thread(target=lambda: self.chat("background", max_tokens=60))
        bg.start()
        time.sleep(0.05)
        long_q, short_q = "long " * 600, "short"
        res = self.race(long_q, short_q)
        bg.join(30)
        self.assertEqual(res[long_q][0], "ok, done.")
        self.assertEqual(res[short_q][0], "ok, done.")
        self.assertLess(res[short_q][1], res[long_q][1] - 0.5, res)
        log = self.log.read_text().splitlines()
        yields = [x for x in log if x.startswith("YIELD ")]
        self.assertEqual(len(yields), 1, log)
        # the long prompt was sent twice: the part read, then again from the slot that held it
        longs = [x.split()[2] for x in log if x.startswith("BGEN") and int(x.split()[2]) > 1000]
        self.assertEqual(len(longs), 2, log)
        self.assertEqual(longs[0], longs[1])
        self.assertFalse(any(self.engine.slot_busy))

    def test_a_long_read_gives_way_a_bounded_number_of_times(self):
        """Short requests keep arriving: the read gives way at most YIELDS_MAX times, then runs to the end."""
        self.start(3, nopp=True)
        long_q = "long " * 700
        out, errors = {}, []

        def go(t, n=64):
            try:
                out[t] = self.chat(t, max_tokens=n)["choices"][0]["message"]["content"]
            except Exception as e:   # noqa: BLE001 - reported below
                errors.append(e)
        a = threading.Thread(target=go, args=(long_q,))
        a.start()
        shorts = []
        for i in range(8):
            time.sleep(0.25)
            t = threading.Thread(target=go, args=(f"short {i}",))
            t.start()
            shorts.append(t)
        for t in shorts + [a]:
            t.join(60)
        self.assertEqual(errors, [])
        self.assertEqual(out[long_q], "ok, done.")
        self.assertEqual([out[f"short {i}"] for i in range(8)], ["ok, done."] * 8)
        yields = [x for x in self.log.read_text().splitlines() if x.startswith("YIELD ")]
        self.assertGreaterEqual(len(yields), 1)
        self.assertLessEqual(len(yields), ProcessEngine.YIELDS_MAX, yields)
        self.assertFalse(any(self.engine.slot_busy))

    def test_a_request_waiting_for_a_slot_leaves_the_control_lines(self):
        """Every slot is taken: the request waits for one without holding the control lines (a read that gave way
        waits in its slot for them), and runs once a slot frees."""
        self.start(2)
        with self.engine.slot_cv:
            self.engine.slot_busy[:] = [True, True]
        res = {}
        th = threading.Thread(target=lambda: res.setdefault("r", self.chat("waits for a slot")))
        th.start()
        time.sleep(1.0)
        self.assertTrue(th.is_alive())
        self.assertFalse(self.engine.ctl.locked())
        self.assertFalse(any(x.startswith("BGEN") for x in self.log.read_text().splitlines()))
        with self.engine.slot_cv:
            self.engine.slot_busy[1] = False
            self.engine.slot_cv.notify_all()
        th.join(30)
        self.assertEqual(res["r"]["choices"][0]["message"]["content"], "ok, done.")
        with self.engine.slot_cv:
            self.engine.slot_busy[0] = False

    def test_reads_that_gave_way_in_every_slot_do_not_stall(self):
        """Two long reads, then short requests: no read gives way to a request that finds no free slot, and
        nothing stalls with every slot holding a read that gave way (issue #2)."""
        self.start(2)
        out, errors = {}, []

        def go(t):
            try:
                out[t] = self.chat(t, max_tokens=16)["choices"][0]["message"]["content"]
            except Exception as e:   # noqa: BLE001 - reported below
                errors.append(e)
        texts = [("aaaa " * 600, 0.0), ("bbbb " * 700, 0.05), ("short one", 0.6), ("short two", 0.1)]
        threads = []
        for t, delay in texts:
            time.sleep(delay)
            threads.append(threading.Thread(target=go, args=(t,)))
            threads[-1].start()
        for th in threads:
            th.join(20)
        self.assertFalse(any(th.is_alive() for th in threads))
        self.assertEqual(errors, [])
        self.assertEqual(sorted(out.values()), ["ok, done."] * 4)
        self.assertFalse(any(self.engine.slot_busy))

    def test_no_way_given_to_a_long_one(self):
        """Two prompts of about the same length: no BYIELD (it only goes to a much shorter one)."""
        self.start(2)
        res = self.race("long " * 600, "lung " * 600)
        self.assertEqual(sorted(r[0] for r in res.values()), ["ok, done."] * 2)
        self.assertFalse(any(x.startswith("YIELD ") for x in self.log.read_text().splitlines()))

    def test_left_alone_it_goes_back_to_the_solo_path(self):
        """A request left alone in a slot returns to the solo path (needs INFO slot_cache=1)."""
        self.start(2, slot_cache=True)
        res = {}
        long = threading.Thread(target=lambda: res.setdefault("long", self.chat("LONGREPLY please", max_tokens=200)))
        long.start()
        time.sleep(0.05)
        short = self.chat("short", max_tokens=200)
        long.join(30)
        self.assertEqual(short["choices"][0]["message"]["content"], "ok, done.")
        self.assertEqual(res["long"]["choices"][0]["message"]["content"], "ok, " + "la " * 15 + "done.")
        kinds = [x.split()[0] for x in self.log.read_text().splitlines()]
        # solo, then both in slots, then the long one alone again: a GEN after the BGENs
        self.assertIn("BGEN", kinds)
        self.assertEqual(kinds[-1], "GEN", kinds)
        self.assertFalse(any(self.engine.slot_busy))
        with self.svc.status_lock:
            self.assertEqual(len(self.svc.history), 2)

    def test_left_alone_on_a_continuous_engine_it_stays_in_its_slot(self):
        """A continuous engine runs a lone slot's solo window where it is: a request left alone is not stopped and
        admitted again (one BGEN a request)."""
        self.start(2, slot_cache=True, continuous=True)
        res = {}
        long = threading.Thread(target=lambda: res.setdefault("long", self.chat("LONGREPLY please", max_tokens=200)))
        long.start()
        time.sleep(0.05)
        short = self.chat("short", max_tokens=200)
        long.join(30)
        self.assertEqual(short["choices"][0]["message"]["content"], "ok, done.")
        self.assertEqual(res["long"]["choices"][0]["message"]["content"], "ok, " + "la " * 15 + "done.")
        kinds = [x.split()[0] for x in self.log.read_text().splitlines()]
        self.assertEqual(kinds, ["BGEN", "BGEN"], kinds)
        self.assertFalse(any(self.engine.slot_busy))

    def test_next_turn_goes_back_to_its_slot(self):
        self.start(2)
        a = list(b"conversation A, first turn")
        cancel = threading.Event()
        blocker = threading.Thread(target=lambda: list(self.engine.generate(list(b"blocker LONGREPLY"), 200, {}, cancel)))
        blocker.start()
        time.sleep(0.05)
        first = [t for t in self.engine.generate(a, 64, {}, cancel) if t is not None]
        blocker.join(30)
        deadline = time.time() + 10                     # a slot left at its stop token is freed at its BDONE
        while not any(self.engine.slot_held) and time.time() < deadline:
            time.sleep(0.02)
        self.assertEqual(first, list(b"ok, done.") + [257])
        # the slot holds the prompt and every token fed: all of the reply but its last token. The engine says which
        # slot covers the next turn's prompt, and the pick follows it
        nxt = a + first[:-1] + [10, 11]
        handle, n = self.engine._hold_prompt(nxt, None)
        with self.engine.ctl:
            meet = self.engine._meet(handle, self.engine.gen)
        self.engine._send(f"PFREE {handle}")
        self.assertEqual(n, len(nxt))
        covered = [b for b, m in enumerate(meet) if m]
        self.assertEqual(len(covered), 1, meet)
        self.assertEqual(meet[covered[0]], len(a) + len(first) - 1)
        self.assertEqual(self.engine.pick_slot(meet, n), covered[0])

    def test_a_failed_window_names_its_error(self):
        # a batch window fails while every request reads its own slot's lines, so no request reads the engine's ERR
        # line before it exits; the death note gives it instead of a guess
        self.start(2, fail=True)
        errors = []

        def go(t):
            try:
                self.chat(t)
            except urllib.error.HTTPError as e:
                errors.append(e.code)

        threads = [threading.Thread(target=go, args=(t,)) for t in ("first question LONGREPLY", "second question")]
        for th in threads:
            th.start()
            time.sleep(0.05)
        for th in threads:
            th.join(30)
        self.assertEqual(len(errors), 2, errors)
        note = self.engine.death_note()
        self.assertIn("exited (code 1)", note)
        self.assertIn("verify batch: layer 34 never rang (graph finished)", note)

    def test_closing_inside_a_window_keeps_the_childs_prefix(self):
        self.start(2, continuous=True, slot_cache=True, multi=8)
        e = self.engine
        prompt = list(b"first turn")
        reply = e.generate(prompt, 32, {}, threading.Event(), session="a")
        try:
            self.assertEqual([next(reply), next(reply)], list(b"ok"))
        finally:
            reply.close()
        slot = next(b for b, owner in e.slot_owner.items() if owner == "a")
        host = e.slot_held[slot]  # PMATCH also refreshes the host's idle-slot counts.
        handle, _ = e._hold_prompt(prompt + list(b"ok, done.") + [10], None)
        try:
            with e.ctl:
                match = e._meet(handle, e.gen)
        finally:
            e._send(f"PFREE {handle}")
        self.assertEqual(match[slot], len(prompt) + len(b"ok, done."))
        self.assertEqual(host, match[slot])

    def test_stop_strings_in_a_batch_slot(self):
        """A stop string cuts the answer with slots too, and the slot is freed for the next request."""
        self.start(2)
        body = {"model": "basalt", "messages": [{"role": "user", "content": "hi LONGREPLY"}], "max_tokens": 64, "reasoning_effort": "none",
                "stop": ["la la"]}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            c = json.loads(r.read().decode())["choices"][0]
        self.assertEqual((c["message"]["content"], c["finish_reason"]), ("ok, ", "stop"))
        self.assertEqual(self.chat("again")["choices"][0]["message"]["content"], "ok, done.")

    def several(self, multi):
        self.start(2, multi=multi)
        texts = ["first question LONGREPLY", "second question, longer"]
        out = {}
        threads = [threading.Thread(target=lambda t=t: out.setdefault(t, self.chat(t))) for t in texts]
        for th in threads:
            th.start()
            time.sleep(0.05)
        for th in threads:
            th.join(30)
        self.assertEqual(out[texts[0]]["choices"][0]["message"]["content"], "ok, " + "la " * 15 + "done.")
        self.assertEqual(out[texts[1]]["choices"][0]["message"]["content"], "ok, done.")

    def test_a_window_gives_several_tokens_in_one_line(self):
        self.several(4)

    def test_a_window_gives_one_token_in_a_line(self):
        self.several(1)

    def slot_drafts(self):
        return {x["id"]: (x["drafts_accepted"], x["drafts_offered"]) for x in self.get("/slots")}

    def test_batch_slot_drafts_come_from_its_bdone(self):
        # BDONE <slot> <n> <fin> <ms> <accepted> <offered>: each slot keeps its own counts
        self.start(2, drafts=True)
        th = threading.Thread(target=lambda: self.chat("blocker LONGREPLY", max_tokens=200))
        th.start()
        time.sleep(0.05)
        self.chat("second")
        th.join(30)
        got = self.slot_drafts()
        self.assertEqual(got, {0: (3, 10), 1: (4, 20)})

    def done_lines(self, texts, gap=0.05):
        """The server's done line of each request, the texts sent `gap` s apart (all at once when 0 is not wanted)."""
        import contextlib
        import io
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            threads = [threading.Thread(target=lambda t=t: self.chat(t, max_tokens=200)) for t in texts]
            for th in threads:
                th.start()
                time.sleep(gap)
            for th in threads:
                th.join(30)
            time.sleep(0.2)
        return [l for l in out.getvalue().splitlines() if " done " in l]

    def test_dl_is_the_engines_windows_alone(self):
        # a request alone runs solo: DONE's last field is its windows, MULTI tokens each: 55 tokens in 19 windows
        self.start(2, multi=3, counts=True, windows=True)
        lines = self.done_lines(["only LONGREPLY"])
        self.assertEqual(len(lines), 1, lines)
        self.assertIn("tg=55", lines[0])
        self.assertIn(" dl=2.9 ", lines[0])
        self.assertEqual(self.svc.history[-1]["draft_len"], 2.89)
        timings, = self.timed_chats(["only LONGREPLY"])
        self.assertEqual((timings["decode_window_tokens"], timings["decode_windows"]), (55, 19))

    def test_dl_is_the_engines_windows_in_the_slots(self):
        # two requests decoding together: each one's windows are its own, over its solo and slot runs
        self.start(2, multi=3, counts=True, windows=True)
        lines = self.done_lines(["first LONGREPLY", "second LONGREPLY"])
        self.assertEqual(len(lines), 2, lines)
        for l in lines:
            self.assertIn("tg=55", l)
            dl = float(l.split(" dl=")[1].split()[0])
            self.assertTrue(2.5 <= dl <= 3.5, l)       # 3 tokens a window, the odd ones out at a run's ends
        self.assertTrue(all(2.5 <= h["draft_len"] <= 3.5 for h in self.svc.history), self.svc.history)

    def test_raw_completion_records_its_decode_windows(self):
        self.start(2, multi=3, counts=True, windows=True)
        req = urllib.request.Request(self.base + "/v1/completions",
                                     data=json.dumps({"prompt": "only LONGREPLY", "max_tokens": 200}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as response:
            tokens = json.load(response)["usage"]["completion_tokens"]
        timings = self.svc.last_timings
        self.assertEqual(timings["decode_window_tokens"], tokens)
        # The fake sends 54 text tokens and a stop token, three per window.
        self.assertEqual((tokens, timings["decode_windows"]), (54, 19))

    def test_no_windows_from_the_engine_no_dl(self):
        self.start(2, multi=3, counts=True)
        lines = self.done_lines(["first LONGREPLY", "second LONGREPLY"])
        self.assertEqual(len(lines), 2, lines)
        self.assertTrue(all(" dl=" not in l and " acc=" in l for l in lines), lines)
        self.assertNotIn("decode_windows", self.svc.last_timings)
        self.assertNotIn("decode_window_tokens", self.svc.last_timings)

    def test_windows_of_a_request_in_several_runs_add_up(self):
        e = ProcessEngine("missing-executable", [], lazy=True)
        e.batch = 2
        carry = [0, 0, 0]
        e._parse_done("DONE 1 10 1.0 2.0 length 0 0 0 0 0 0 0 0.0 10 0 1")          # the admission: one window
        e._carry_drafts(carry, False)
        e._bdone_last("BDONE 0 30 stop 9.0 20 40 6".split())                         # the slot: six windows
        e._carry_drafts(carry, True)
        self.assertEqual(e.last["windows"], 7)
        self.assertEqual((e.last["drafts_accepted"], e.last["drafts_offered"]), (20, 40))
        e._bdone_last("BDONE 0 30 stop 9.0 20 40".split())                           # an older engine: no windows
        self.assertNotIn("windows", e.last)

    def timed_chats(self, texts, gap=0.05, max_tokens=200):
        """Each text as a streamed request started `gap` s after the previous; the `timings` of every reply."""
        out = [None] * len(texts)

        def go(i):
            body = {"model": "basalt", "messages": [{"role": "user", "content": texts[i]}], "max_tokens": max_tokens,
                    "reasoning_effort": "none", "stream": True, "stream_options": {"include_usage": True}}
            req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                for raw in r:
                    line = raw.decode().strip()
                    if line.startswith("data:") and line[5:].strip() != "[DONE]":
                        j = json.loads(line[5:])
                        if j.get("timings"):
                            out[i] = j["timings"]

        threads = [threading.Thread(target=go, args=(i,)) for i in range(len(texts))]
        for th in threads:
            th.start()
            time.sleep(gap)
        for th in threads:
            th.join(30)
        return out

    def usages(self, texts, gap=0.05, max_tokens=200):
        """Each text as a streamed request started `gap` s after the previous; the `usage` of every reply."""
        out = [None] * len(texts)

        def go(i):
            body = {"model": "basalt", "messages": [{"role": "user", "content": texts[i]}], "max_tokens": max_tokens,
                    "reasoning_effort": "none", "stream": True, "stream_options": {"include_usage": True}}
            req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                for raw in r:
                    line = raw.decode().strip()
                    if line.startswith("data:") and line[5:].strip() != "[DONE]":
                        j = json.loads(line[5:])
                        if j.get("usage"):
                            out[i] = j["usage"]

        threads = [threading.Thread(target=go, args=(i,)) for i in range(len(texts))]
        for th in threads:
            th.start()
            time.sleep(gap)
        for th in threads:
            th.join(30)
        return out

    def test_cached_tokens_are_the_prompt_found_in_an_earlier_cache(self):
        self.start(2, reuse=True)
        text = "a long enough question to share " + "z" * 100
        cold = self.usages([text])[0]
        self.assertEqual(cold["prompt_tokens_details"]["cached_tokens"], 0)        # nothing cached before it
        again = self.usages([text])[0]
        cached = again["prompt_tokens_details"]["cached_tokens"]
        self.assertGreater(cached, 0)
        self.assertLessEqual(cached, again["prompt_tokens"])

    def test_tokens_a_request_generates_are_not_cached_for_it(self):
        self.start(2, reuse=True, counts=True)
        # the blocker starts solo and moves to a slot: its second run finds its own prompt and tokens in the slot
        got = self.usages(["blocker LONGREPLY " + "x" * 100, "second one"], gap=0.1, max_tokens=400)
        kinds = [l.split()[0] for l in self.log.read_text().splitlines()]
        self.assertEqual(kinds[:2], ["GEN", "BGEN"], kinds)
        for u in got:
            self.assertEqual(u["prompt_tokens_details"]["cached_tokens"], 0, u)
            self.assertGreater(u["completion_tokens"], 1)

    def test_cached_tokens_never_pass_the_prompt_when_a_slot_extends_it(self):
        self.start(2, reuse=True, counts=True, slot_cache=True)
        text = "blocker LONGREPLY " + "x" * 100
        self.usages([text, "second one"], gap=0.1, max_tokens=400)
        got = self.usages([text, "another"], gap=0.1, max_tokens=400)
        u = got[0]
        self.assertLessEqual(u["prompt_tokens_details"]["cached_tokens"], u["prompt_tokens"], u)

    def convo(self, msgs, text, headers=None):
        """One more turn of the conversation `msgs`: its usage; the reply is added to `msgs`."""
        msgs.append({"role": "user", "content": text})
        body = {"model": "basalt", "messages": msgs, "max_tokens": 16, "reasoning_effort": "none"}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", **(headers or {})})
        with urllib.request.urlopen(req, timeout=120) as r:
            j = json.loads(r.read().decode())
        msgs.append({"role": "assistant", "content": j["choices"][0]["message"]["content"]})
        return j["usage"]

    def kept(self, u, before):
        """Whether a turn reused the previous turn's whole prompt, but for a short tail."""
        return u["prompt_tokens_details"]["cached_tokens"] >= before - 40

    def test_alternating_conversations_each_keep_their_slot_when_slot_0_is_the_solo_session(self):
        self.start(2, reuse=True, slot_cache=True, slot0_solo=True, ready=200000)
        a = [{"role": "user", "content": "conversation A " + "a" * 70000}, {"role": "assistant", "content": "ok, done."}]
        b = [{"role": "user", "content": "conversation B " + "b" * 60000}, {"role": "assistant", "content": "ok, done."}]
        sizes = {"a": self.convo(a, "first")["prompt_tokens"], "b": self.convo(b, "first")["prompt_tokens"]}
        for turn in range(4):                    # every request alone: they alternate
            for name, msgs in (("a", a), ("b", b)):
                u = self.convo(msgs, f"turn {turn} " + name * 300)
                self.assertTrue(self.kept(u, sizes[name]), (name, turn, u, sizes[name]))
                sizes[name] = u["prompt_tokens"]
        for turn in range(3):                    # one conversation alone for a while
            u = self.convo(a, f"alone {turn}")
            self.assertTrue(self.kept(u, sizes["a"]), (turn, u, sizes["a"]))
            sizes["a"] = u["prompt_tokens"]
        u = self.convo(b, "back")                # and the other one is still where it was
        self.assertTrue(self.kept(u, sizes["b"]), (u, sizes["b"]))
        sizes["b"] = u["prompt_tokens"]
        kinds = {x.split()[0] for x in self.log.read_text().splitlines() if not x.startswith("YIELD")}
        self.assertEqual(kinds, {"BGEN"})        # a lone request is a batch of one: no solo run copies into slot 0

    def test_a_lone_request_runs_solo_in_the_slot_holding_its_conversation_when_the_engine_can(self):
        self.start(2, reuse=True, slot_cache=True, slot0_solo=True, solo_any=True, ready=200000)
        a = [{"role": "user", "content": "conversation A " + "a" * 70000}, {"role": "assistant", "content": "ok, done."}]
        b = [{"role": "user", "content": "conversation B " + "b" * 60000}, {"role": "assistant", "content": "ok, done."}]
        sizes = {"a": self.convo(a, "first")["prompt_tokens"], "b": self.convo(b, "first")["prompt_tokens"]}
        for turn in range(3):                    # every request alone: they alternate
            for name, msgs in (("a", a), ("b", b)):
                u = self.convo(msgs, f"turn {turn} " + name * 300)
                self.assertTrue(self.kept(u, sizes[name]), (name, turn, u, sizes[name]))
                sizes[name] = u["prompt_tokens"]
        reqs = [x.split() for x in self.log.read_text().splitlines() if not x.startswith("YIELD")]
        self.assertEqual({r[0] for r in reqs}, {"SGEN"})          # solo runs, in place: no batch of one
        slots = [r[1] for r in reqs]
        self.assertEqual(sorted(set(slots)), ["0", "1"])
        self.assertEqual(slots[2:], slots[:2] * 3, slots)         # each conversation returns to its own slot

    def test_a_short_request_beside_a_large_idle_conversation_keeps_its_kv(self):
        self.start(2, reuse=True, slot_cache=True, slot0_solo=True, solo_any=True, share_head=True, ready=200000)
        a = [{"role": "user", "content": "conversation A " + "a" * 20000}, {"role": "assistant", "content": "ok, done."}]
        size = self.convo(a, "first")["prompt_tokens"]
        # another conversation, short, sharing only the chat template's head with A's: the engine says it covers that head
        u = self.convo([{"role": "user", "content": "short question"}], "beside")
        self.assertLess(u["prompt_tokens_details"]["cached_tokens"], 100, u)
        u = self.convo(a, "after the short one")
        self.assertTrue(self.kept(u, size), (u, size))            # the long conversation kept its K/V
        slots = [x.split()[1] for x in self.log.read_text().splitlines() if not x.startswith("YIELD")]
        self.assertNotEqual(slots[0], slots[1], slots)            # the short one took the slot holding nothing
        self.assertEqual(slots[2], slots[0], slots)               # and the long one came back to its own

    def test_a_third_conversation_evicts_the_least_recently_used_slot(self):
        self.start(2, reuse=True, slot_cache=True, slot0_solo=True, ready=200000)
        a = [{"role": "user", "content": "conversation A " + "a" * 20000}, {"role": "assistant", "content": "ok, done."}]
        b = [{"role": "user", "content": "conversation B " + "b" * 20000}, {"role": "assistant", "content": "ok, done."}]
        c = [{"role": "user", "content": "conversation C " + "c" * 20000}, {"role": "assistant", "content": "ok, done."}]
        sizes = [self.convo(m, "first")["prompt_tokens"] for m in (a, b)]
        sizes[0] = self.convo(a, "again")["prompt_tokens"]              # A is now the most recently used
        self.assertLess(self.convo(c, "first")["prompt_tokens_details"]["cached_tokens"], 100)   # (the template's head)
        u = self.convo(a, "after C")
        self.assertTrue(self.kept(u, sizes[0]), (u, sizes))             # A kept its slot
        u = self.convo(b, "after C")                                    # B was the one evicted
        self.assertLess(u["prompt_tokens_details"]["cached_tokens"], 100, u)

    def test_slot_rows_are_the_engine_s_slots(self):
        # each idle row shows what its own engine slot holds for the next turn, not the last request it showed
        self.start(3, reuse=True, slot_cache=True, slot0_solo=True, ready=200000)
        a = [{"role": "user", "content": "conversation A " + "a" * 2000}, {"role": "assistant", "content": "ok, done."}]
        b = [{"role": "user", "content": "conversation B " + "b" * 4000}, {"role": "assistant", "content": "ok, done."}]
        self.chat("short")
        self.convo(a, "first")
        self.convo(b, "first")
        self.convo(a, "next")
        rows = self.get("/slots")
        held = list(self.engine.slot_held)
        self.assertEqual(sum(1 for n in held if n), 3, held)        # the short request and both conversations
        self.assertEqual([r["ctx_used"] for r in rows], held)
        self.assertFalse(any(r["is_processing"] for r in rows))

    def check_counts(self, timings, batch_admissions):
        # the fake drafts 2 per accepted; the admission's own token is nobody's draft
        for t in timings:
            self.assertIsNotNone(t)
            self.assertEqual(t["draft_n_accepted"], t["predicted_n"] - batch_admissions, t)
            self.assertEqual(t["draft_n"], 2 * t["draft_n_accepted"], t)

    # ---- session affinity: the header picks the slot -----------------------------------------------------------------
    def chat_session(self, text, headers=None, max_tokens=64):
        """A chat completion carrying a session header (the flow id a client or its load balancer already sends)."""
        body = {"model": "basalt", "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens,
                "reasoning_effort": "none"}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", **(headers or {})})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode())

    def together(self, jobs):
        """Run every job at the same instant: a request alone on an idle engine runs solo without choosing a slot, so
        a slot is only picked (and a session only claimed) when requests overlap."""
        barrier, out, errors = threading.Barrier(len(jobs)), [], []

        def go(job):
            try:
                barrier.wait(10)
                out.append(job())
            except Exception as e:   # noqa: BLE001 - reported below
                errors.append(e)
        threads = [threading.Thread(target=go, args=(j,)) for j in jobs]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        self.assertEqual(errors, [])
        return out

    def slots_of(self, session):
        """The slots the engine has bound to `session`."""
        return {b for b, o in self.engine.slot_owner.items() if o == session}

    def test_the_same_session_lands_in_the_same_slot(self):
        """A session's next turn, continuing its conversation, lands in the slot its K/V sits in, although a third,
        unowned slot is free (which admission would otherwise prefer)."""
        self.start(3, reuse=True, slot_cache=True, slot0_solo=True, solo_any=True, ready=200000)
        a = [{"role": "user", "content": "alpha " * 40}, {"role": "assistant", "content": "ok, done."}]
        b = [{"role": "user", "content": "beta " * 30}, {"role": "assistant", "content": "ok, done."}]
        self.convo(a, "first", {"x-session-id": "s1"})
        self.convo(b, "first", {"x-session-id": "s2"})
        first = {"s1": self.slots_of("s1"), "s2": self.slots_of("s2")}
        self.assertEqual([len(v) for v in first.values()], [1, 1])   # the headers reached the engine: one slot each
        self.assertNotEqual(first["s1"], first["s2"])                # two conversations, two slots
        self.together([lambda: self.convo(a, "second", {"x-session-id": "s1"}),
                       lambda: self.convo(b, "second", {"x-session-id": "s2"})])
        self.assertEqual({"s1": self.slots_of("s1"), "s2": self.slots_of("s2")}, first)   # each kept its own
        self.assertFalse(any(self.engine.slot_busy))

    def test_a_per_request_id_is_not_a_session(self):
        """x-client-request-id names one request, so pinning a slot with it would give every turn a slot of its own."""
        self.start(3)
        self.together([lambda: self.chat_session("epsilon " * 10, {"x-client-request-id": "req-1"}),
                       lambda: self.chat_session("zeta " * 11, {"x-client-request-id": "req-2"})])
        self.assertEqual(self.engine.slot_owner, {})

    def test_the_session_headers_a_load_balancer_sends_all_count(self):
        self.start(8)
        hdrs = ("x-opencode-session-id", "x-opencode-session", "x-llm-flow-id", "x-claude-code-session-id",
                "x-session-id", "x-session-affinity", "x-grok-conv-id", "x-grok-session-id")
        self.together([(lambda h=h, n=n: self.chat_session("turn " * n, {h: "s-" + h}))
                       for n, h in enumerate(hdrs)])
        owners = set(self.engine.slot_owner.values())
        for h in hdrs:
            self.assertIn("s-" + h, owners, h)

    def test_opencode_and_custom_session_headers_take_precedence(self):
        self.start(3)
        self.together([lambda: self.chat_session("alpha " * 10, {"x-session-id": "parent", "x-opencode-session-id": "child-1"}),
                       lambda: self.chat_session("beta " * 10, {"x-session-id": "parent", "x-opencode-session-id": "child-2"})])
        owners = set(self.engine.slot_owner.values())
        self.assertIn("child-1", owners)
        self.assertIn("child-2", owners)
        self.svc.session_headers = ("x-custom-conv",)
        self.together([lambda: self.chat_session("gamma " * 10, {"x-opencode-session-id": "child-1", "x-custom-conv": "custom-9"}),
                       lambda: self.chat_session("delta " * 10, {"x-opencode-session-id": "child-2", "x-custom-conv": "custom-10"})])
        owners = set(self.engine.slot_owner.values())
        self.assertIn("custom-9", owners)
        self.assertIn("custom-10", owners)

    def test_x_session_conversations_1_pins_session_to_one_slot(self):
        self.start(3)
        h = {"x-session-id": "pi-1", "x-session-conversations": "1"}
        out = self.together([lambda: self.chat_session("alpha " * 10, h),
                             lambda: self.chat_session("beta " * 14, h)])
        self.assertEqual(len(out), 2)
        slots = [int(x.split()[1]) for x in self.log.read_text().splitlines() if x.startswith(("BGEN", "SGEN"))]
        self.assertEqual(len(set(slots)), 1, slots)                  # serialized on its own single slot
        self.assertEqual(self.slots_of("pi-1"), set(slots))

    def test_overlapping_requests_of_one_session_spread_over_slots(self):
        """A session's slot is busy with its first request: the second takes a free slot of its own, without giving
        the first one up (the next turn of each conversation finds its K/V)."""
        self.start(3)
        out = self.together([lambda: self.chat_session("alpha " * 10, {"x-claude-code-session-id": "s1"}),
                             lambda: self.chat_session("beta " * 14, {"x-claude-code-session-id": "s1"})])
        self.assertEqual(len(out), 2)                                # neither waits on the other: both complete
        for r in out:
            self.assertEqual(r["choices"][0]["message"]["content"], "ok, done.")
        slots = [int(x.split()[1]) for x in self.log.read_text().splitlines() if x.startswith(("BGEN", "SGEN"))]
        self.assertEqual(len(set(slots)), 2, slots)                  # two slots, not one request queued behind the other
        self.assertEqual(self.slots_of("s1"), set(slots))            # both conversations kept a slot of the session
        self.assertFalse(any(self.engine.slot_busy))                 # nothing is left held
        # another turn of the session does not change what it holds (this one runs solo: no slot is picked)
        self.chat_session("alpha " * 10 + " more", {"x-claude-code-session-id": "s1"})
        self.assertEqual(self.slots_of("s1"), set(slots))

    def test_two_agents_of_one_session_keep_their_slots_with_sequential_turns(self):
        """The two agents' turns do not overlap (an agent's tool call runs between turns): the second agent's first
        prompt shares only the template head with the first's slot, which must not look like its conversation."""
        self.start(2, reuse=True, slot_cache=True, slot0_solo=True, solo_any=True, ready=200000)
        a = [{"role": "user", "content": "agent A " + "a" * 8000}, {"role": "assistant", "content": "ok, done."}]
        b = [{"role": "user", "content": "agent B " + "b" * 6000}, {"role": "assistant", "content": "ok, done."}]
        h = {"x-claude-code-session-id": "s1"}
        sizes = {"a": self.convo(a, "first", h)["prompt_tokens"], "b": self.convo(b, "first", h)["prompt_tokens"]}
        for turn in range(3):
            for name, msgs in (("a", a), ("b", b)):
                u = self.convo(msgs, f"turn {turn} {name}", h)
                self.assertTrue(self.kept(u, sizes[name]), (name, turn, u, sizes[name]))
                sizes[name] = u["prompt_tokens"]
        self.assertEqual(self.slots_of("s1"), {0, 1})

    def test_two_agents_of_one_session_keep_their_own_slots(self):
        """Two subagents of one session send the same session id (Claude Code's x-claude-code-session-id, OpenCode's
        X-Session-Id/x-session-affinity, which name the parent), each with its own conversation.  Every turn continues
        the K/V its own slot holds, rather than the two swapping slots and re-reading."""
        self.start(2, reuse=True, slot_cache=True, slot0_solo=True, solo_any=True, ready=200000)
        a = [{"role": "user", "content": "agent A " + "a" * 8000}, {"role": "assistant", "content": "ok, done."}]
        b = [{"role": "user", "content": "agent B " + "b" * 6000}, {"role": "assistant", "content": "ok, done."}]
        h = {"x-claude-code-session-id": "s1"}
        sizes = {"a": self.convo(a, "first", h)["prompt_tokens"],
                 "b": self.convo(b, "first", h)["prompt_tokens"]}
        for turn in range(3):
            out, errors = {}, []

            def go(name, msgs):
                try:
                    out[name] = self.convo(msgs, f"turn {turn} {name}", h)
                except Exception as e:   # noqa: BLE001 - reported below
                    errors.append((name, e))
            threads = [threading.Thread(target=go, args=(n, m)) for n, m in (("a", a), ("b", b))]
            for t in threads:
                t.start()
            for t in threads:
                t.join(120)
            self.assertEqual(errors, [])
            self.assertEqual(set(out), {"a", "b"})
            for name in ("a", "b"):
                u = out[name]
                self.assertTrue(self.kept(u, sizes[name]), (name, turn, u, sizes[name]))
                sizes[name] = u["prompt_tokens"]
        # both conversations kept a slot of the session's own
        self.assertEqual({b for b, o in self.engine.slot_owner.items() if o == "s1"}, {0, 1})

    def test_timings_of_a_solo_request_carry_its_draft_counts(self):
        self.start(2, counts=True)
        self.check_counts(self.timed_chats(["alone LONGREPLY"]), 0)

    def test_timings_of_requests_in_batch_slots_carry_their_own_draft_counts(self):
        self.start(2, counts=True)
        # the second request arrives while the first reads its prompt, so both run in slots
        self.check_counts(self.timed_chats(["first LONGREPLY " + "x" * 400, "second LONGREPLY " + "y" * 400], gap=0), 1)

    def test_timings_of_a_request_that_moves_from_solo_to_a_slot_sum_both_parts(self):
        self.start(2, counts=True)
        got = self.timed_chats(["blocker LONGREPLY", "second one"], gap=0.1)
        kinds = [l.split()[0] for l in self.log.read_text().splitlines()]
        self.assertEqual(kinds[:2], ["GEN", "BGEN"], kinds)          # the blocker did start solo and moved
        self.check_counts(got[:1], 1)
        self.check_counts(got[1:], 1)

    def test_timings_of_a_request_that_returns_from_a_slot_to_solo_sum_all_parts(self):
        self.start(2, counts=True, slot_cache=True, windows=True)
        got = self.timed_chats(["blocker LONGREPLY", "second one"], gap=0.1, max_tokens=400)
        kinds = [l.split()[0] for l in self.log.read_text().splitlines()]
        self.assertEqual(kinds, ["GEN", "BGEN", "BGEN", "GEN"], kinds)    # solo, a slot (and the other's), solo again
        self.check_counts(got[:1], 1)
        self.check_counts(got[1:], 1)
        history = {r["output_tokens"]: r for r in self.svc.history}
        for timings in got:
            tokens = timings["predicted_n"]
            self.assertEqual(timings["decode_window_tokens"], tokens)
            self.assertEqual(round(tokens / timings["decode_windows"], 2), history[tokens]["draft_len"])

    def test_the_prompt_time_of_a_request_that_moves_between_solo_and_slots_is_its_read_not_the_last_run(self):
        """A request that goes solo -> slot -> solo again reads its prompt once; the runs after the first re-read one
        token, and their ~0 ms must not become the request's prompt time (a huge tok/s in the done line)."""
        from serve.service import done_line
        self.start(2, counts=True, slot_cache=True, pms=True)
        got = self.timed_chats(["blocker LONGREPLY", "second one"], gap=0.1, max_tokens=400)
        kinds = [l.split()[0] for l in self.log.read_text().splitlines()]
        self.assertEqual(kinds, ["GEN", "BGEN", "BGEN", "GEN"], kinds)
        t = got[0]
        self.assertGreaterEqual(t["prompt_ms"], 500.0)
        self.assertLess(t["prompt_ms"], 502.0)
        self.assertLess(t["prompt_per_second"], t["prompt_n"] * 2.0)         # n tokens in ~0.5 s
        self.assertIn(" 0.5s", done_line(0, t["prompt_n"], 1, "stop", False, t, 0.5, 1.0))
        self.assertEqual(got[1]["prompt_ms"], 500.0)                          # the other request read its own once

    def test_old_bdone_without_counts_keeps_drafts_unknown(self):
        self.start(2)
        th = threading.Thread(target=lambda: self.chat("blocker LONGREPLY", max_tokens=200))
        th.start()
        time.sleep(0.05)
        self.chat("second")
        th.join(30)
        self.assertEqual(self.slot_drafts(), {0: (None, None), 1: (None, None)})

    def test_context_is_what_each_slot_holds(self):
        # the engine's context is the slots' own (the server divides --max-context): /slots, /props and /v1/models
        # say it, and the 400 for a prompt over it names it
        self.start(3, ready=1024)
        self.assertEqual([x["n_ctx"] for x in self.get("/slots")], [1024, 1024, 1024])
        self.assertEqual(self.get("/props")["default_generation_settings"]["n_ctx"], 1024)
        self.assertEqual(self.get("/v1/models")["data"][0]["meta"]["n_ctx"], 1024)
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.chat("long " * 1100)
        self.assertEqual(cm.exception.code, 400)
        self.assertIn("(1024)", cm.exception.read().decode())

    # ---- the side slot (--side-context) --------------------------------------------------------------------------

    def requests(self):
        return [x.split() for x in self.log.read_text().splitlines() if x.startswith(("GEN", "BGEN", "SGEN"))]

    def test_the_engine_reports_the_side_slot_and_the_contexts(self):
        self.start(3, ready=4096, side=1024)
        self.assertEqual((self.engine.batch, self.engine.side_slot), (3, 2))
        self.assertEqual(self.engine.slot_ctx, (4096, 4096, 1024))
        self.assertEqual([self.engine.slot_context(b) for b in range(3)], [4096, 4096, 1024])
        self.assertEqual(self.engine.side_context(), 1024)

    def test_a_side_request_goes_to_the_side_slot_as_a_batch_request(self):
        self.start(3, ready=4096, side=1024)
        side = self.chat("sort this request", cache_slot="side")
        self.assertEqual(side["choices"][0]["message"]["content"], "ok, done.")
        self.assertEqual([r[:2] for r in self.requests()], [["BGEN", "2"]])
        self.chat("an ordinary one")
        self.chat("another one", cache_slot="main")
        self.assertNotIn(["BGEN", "2"], [r[:2] for r in self.requests()[1:]])     # whatever slot (or solo) they took, not the side's

    def test_ordinary_requests_never_take_the_side_slot(self):
        self.start(3, ready=4096, side=1024)
        texts = ["first question LONGREPLY", "second question, longer", "a third one waits for a conversation slot"]
        out, errors = {}, []

        def go(t):
            try:
                out[t] = self.chat(t)["choices"][0]["message"]["content"]
            except Exception as e:   # noqa: BLE001 - reported below
                errors.append(e)
        threads = [threading.Thread(target=go, args=(t,)) for t in texts]
        for th in threads:
            th.start()
            time.sleep(0.05)
        for th in threads:
            th.join(30)
        self.assertEqual(errors, [])
        self.assertEqual(len(out), 3)
        batch = [r for r in self.requests() if r[0] == "BGEN"]
        self.assertTrue(batch)
        self.assertNotIn("2", [r[1] for r in batch], self.requests())        # three requests, two slots: the third waited
        self.assertFalse(any(self.engine.slot_busy))

    def test_a_busy_side_slot_queues_side_calls_without_taking_a_conversation_slot(self):
        self.start(3, ready=4096, side=1024)
        out, errors = [], []

        def go(i):
            try:
                out.append(self.chat(f"side call number {i} LONGREPLY", cache_slot="side")["choices"][0]["message"]["content"])
            except Exception as e:   # noqa: BLE001 - reported below
                errors.append(e)
        threads = [threading.Thread(target=go, args=(i,)) for i in range(3)]
        seen = []
        for th in threads:
            th.start()
            time.sleep(0.05)
        deadline = time.time() + 30
        while any(th.is_alive() for th in threads) and time.time() < deadline:
            with self.engine.slot_cv:
                seen.append((list(self.engine.slot_busy), self.engine.side_queued))
            time.sleep(0.01)
        for th in threads:
            th.join(30)
        self.assertEqual(errors, [])
        self.assertEqual(len(out), 3)
        self.assertEqual([r[:2] for r in self.requests()], [["BGEN", "2"]] * 3)
        self.assertTrue(all(not busy[0] and not busy[1] for busy, _ in seen), "a side call held a conversation slot")
        self.assertTrue(any(queued > 0 for _, queued in seen), "no side call was seen waiting")
        active = [int(r[3]) for r in self.requests()]
        self.assertEqual(active, [0, 0, 0], active)                          # one at a time in the side slot
        self.assertEqual(self.engine.side_queued, 0)

    def test_an_over_long_side_prompt_falls_back_to_the_ordinary_slots(self):
        self.start(3, ready=4096, side=1024)
        reply = self.chat("long " * 400, cache_slot="side")                  # about 2000 tokens: over the side slot's 1024
        self.assertEqual(reply["choices"][0]["message"]["content"], "ok, done.")
        self.assertNotIn("2", [r[1] for r in self.requests()])

    def test_a_bad_cache_slot_is_a_400(self):
        self.start(3, ready=4096, side=1024)
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.chat("hi", cache_slot="both")
        self.assertEqual(cm.exception.code, 400)
        self.assertIn("cache_slot", cm.exception.read().decode())


class SessionAffinity(PickSlot):
    """A session header keeps a conversation in its own slot, so the next turn continues the K/V already there."""

    def test_a_repeated_session_takes_its_own_slot(self):
        e = self.engine(3)
        self.hold(e, [[1, 2, 3, 4], [1, 2], [9, 9]])
        e.slot_used = [0.0, 1.0, 2.0]
        # the longest held prefix would be slot 0; the session owns slot 1 and that wins
        self.assertEqual(self.pick(e, [1, 2, 3, 4, 5], session="s1"), 0)
        e.claim_slot(1, "s1")
        self.assertEqual(self.pick(e, [1, 2, 3, 4, 5], session="s1"), 1)
        self.assertEqual(e.slot_owner, {1: "s1"})

    def test_a_prompt_the_sessions_slots_hold_none_of_takes_an_unowned_slot(self):
        """A second conversation of the session (a subagent's) must not overwrite the one its slot holds: with no
        slot of its own holding the start of the prompt, an unowned one is taken first."""
        e = self.engine(3)
        self.hold(e, [[1, 2, 3, 4], [7, 8], []])
        e.claim_slot(0, "s1")
        self.assertEqual(self.pick(e, [5, 6, 7], session="s1"), 2)   # no match anywhere: an empty slot
        e.claim_slot(2, "s1")
        self.assertEqual(e.slot_owner, {0: "s1", 2: "s1"})
        e.claim_slot(1, "s2")
        self.hold(e, [[1, 2, 3, 4], [7, 8], [3, 4]])
        e.slot_used = [5.0, 0.0, 1.0]
        self.assertEqual(self.pick(e, [5, 6, 7], session="s1"), 2)   # nothing unowned: its own least recently used

    def test_another_sessions_slot_is_taken_only_when_no_unowned_one_is_free(self):
        e = self.engine(3)
        self.hold(e, [[], [], []])
        e.claim_slot(0, "s1")
        e.claim_slot(1, "s2")
        # slot 2 is unowned, so a third session gets it rather than evicting anyone
        self.assertEqual(self.pick(e, [7], session="s3"), 2)
        # with no unowned slot free, a session takes another's - the least recently used of them
        e.slot_busy = [True, True, True]
        self.assertIsNone(self.pick(e, [7], session="s3"))
        e.slot_busy = [False, False, True]
        e.slot_used = [5.0, 1.0, 0.0]
        self.assertEqual(self.pick(e, [7], session="s3"), 1)   # slot 1 is the least recently used of {0, 1}
        e.claim_slot(1, "s3")
        # s2 lost its slot and s3 owns it now; one slot, one owner
        self.assertNotIn("s2", set(e.slot_owner.values()))
        self.assertEqual(e.slot_owner, {0: "s1", 1: "s3"})

    def test_a_session_keeps_every_slot_its_conversations_took(self):
        """A session may run several conversations at once (parallel agents, a retry): each keeps its slot, so the
        second one does not free the first (whose K/V the next turn of that conversation continues)."""
        e = self.engine(3)
        e.claim_slot(0, "s1")
        e.claim_slot(2, "s1")
        self.assertEqual(e.slot_owner, {0: "s1", 2: "s1"})

    def test_a_sessions_own_slots_are_picked_by_the_held_prefix(self):
        e = self.engine(3)
        self.hold(e, [[1, 2, 3, 4], [1, 2], []])
        e.claim_slot(0, "s1")
        e.claim_slot(1, "s1")
        e.claim_slot(2, "s2")
        self.assertEqual(self.pick(e, [1, 2, 3, 4, 5], session="s1"), 0)   # the slot holding the longer start
        self.assertEqual(self.pick(e, [1, 2, 9], session="s1"), 1)
        e.slot_used = [5.0, 1.0, 0.0]
        self.assertEqual(self.pick(e, [7, 8], session="s1"), 1)            # no match: its least recently used

    def test_no_session_behaves_exactly_as_before(self):
        e = self.engine(3)
        self.hold(e, [[1, 2, 3], [], [1, 2, 3, 4, 5]])
        e.slot_used = [5.0, 0.0, 9.0]
        before = [self.pick(e, p) for p in ([1, 2, 3, 4, 5, 6], [1, 2, 3, 9], [7, 8], [1, 2, 3])]
        e.claim_slot(0, None)            # a claim with no session is a no-op
        self.assertEqual(e.slot_owner, {})
        after = [self.pick(e, p, None) for p in ([1, 2, 3, 4, 5, 6], [1, 2, 3, 9], [7, 8], [1, 2, 3])]
        self.assertEqual(before, after)

    def test_empty_owned_slot_is_reused_when_prompt_cache_is_off(self):
        """With prompt-cache=0 (slot_held == 0), a session's free empty slot is reused instead of drifting."""
        e = self.engine(3)
        self.hold(e, [[], [], []])
        e.claim_slot(0, "s1")
        self.assertEqual(self.pick(e, [1, 2, 3], session="s1"), 0)
        self.assertEqual(e.slot_owner, {0: "s1"})
        # When slot 0 holds a non-matching cached conversation, s1 still takes an unowned slot instead of clobbering it.
        self.hold(e, [[9, 8, 7], [], []])
        self.assertEqual(self.pick(e, [1, 2, 3], session="s1"), 1)


class RestartRaces(unittest.TestCase):
    """Concurrent engine restarts must neither deadlock _hold_prompt nor reuse a stale-generation slot."""

    def test_hold_prompt_raises_engine_died_when_engine_restarts_mid_wait(self):
        import io
        import queue
        from serve.engine.errors import EngineDied

        e = ProcessEngine("missing-executable", [], lazy=True)
        e.prompt_lock = threading.Lock()
        e.wlock = threading.Lock()
        e.gen = 1
        e.prompt_q = queue.Queue()
        e.proc = mock.Mock()
        e.proc.stdin = io.StringIO()
        e.proc.poll.return_value = None  # engine stays alive as gen 2

        def bump_gen():
            time.sleep(0.05)
            # simulate restart() replacing prompt_q and advancing gen while alive() stays True
            e.prompt_q = queue.Queue()
            e.gen = 2

        t = threading.Thread(target=bump_gen)
        t.start()
        t0 = time.monotonic()
        with self.assertRaises(EngineDied):
            e._hold_prompt([1, 2, 3], None)
        t.join(5)
        self.assertLess(time.monotonic() - t0, 5.0)
        # prompt_lock must be released so subsequent callers are not deadlocked
        acquired = e.prompt_lock.acquire(timeout=1.0)
        self.assertTrue(acquired)
        e.prompt_lock.release()

    def test_stale_gen_slot_not_reused_or_cleared_on_restart_during_take_control(self):
        import queue
        from serve.engine.process import AdmissionQueue

        e = ProcessEngine("missing-executable", [], lazy=True)
        e.ctl = threading.Lock()
        e.slot_cv = threading.Condition()
        e.admission = AdmissionQueue()
        e.slot_ends = 0
        e.batch = 2
        e.max_context = 4096
        e.info = {"slot0_solo": 1}
        e.gen = 1
        e.slot_busy = [False, False]
        e.slot_held = [0, 0]
        e.slot_epoch = [0, 0]
        e.slot_used = [0.0, 0.0]
        e.slot_order = [0, 1]
        e.slot_owner = {}
        e.slot_thread = [None, None]
        e.slot_q = [queue.Queue(), queue.Queue()]
        e.slot_live = [None, None]
        e.waiting = 0
        e.ctl_epoch = 0

        sent = []
        e._send = sent.append
        e.alive = lambda: True
        e.eos_ids = lambda: set()
        e._hold_prompt = lambda ids, emb: (1, len(ids))
        e._meet = lambda handle, born: [0, 0]

        calls = [0]

        def fake_take_control(cancel, prompt_size, after_epoch=None):
            calls[0] += 1
            if calls[0] == 2:
                # engine restarts to gen 2 while waiting for control; another request claims slot 0 on gen 2
                e.gen = 2
                e.slot_busy = [True, False]
                e.slot_q = [queue.Queue(), queue.Queue()]
            e.ctl.acquire()
            if False:
                yield None
            return True

        def fake_control(cancel, on_tok, **kw):
            e._ctl_result = (1, 0)  # finish cleanly after admission
            if False:
                yield None

        e._take_control = fake_take_control
        e._control = fake_control

        # force first pick_slot to wait once (releasing ctl -> holding=False), then pick slot 0 on gen 1
        picks = [None, 0, 1]

        def fake_pick(meet, size, session=None, pin_session=False):
            if picks:
                val = picks.pop(0)
                if val is None:
                    threading.Timer(0.02, lambda: (e.slot_cv.acquire(), e.slot_cv.notify_all(), e.slot_cv.release())).start()
                return val
            return 1

        e.pick_slot = fake_pick
        cancel = threading.Event()
        list(e._generate_batched([1, 2, 3], {"handle": 1, "gen": 1}, 3, 4, {}, cancel, None, None, None))
        # must NOT have sent BGEN 0 (which belongs to another request on gen 2) and must NOT have cleared slot_busy[0]
        bgen_cmds = [s for s in sent if s.startswith("BGEN ")]
        self.assertEqual(len(bgen_cmds), 1, sent)
        self.assertTrue(bgen_cmds[0].startswith("BGEN 1 "), bgen_cmds)
        self.assertTrue(e.slot_busy[0])
        self.assertFalse(e.slot_busy[1])

    def test_waiter_refreshes_pmatch_after_busy_slot_finishes(self):
        """A waiter that ran PMATCH while all slots were busy re-runs PMATCH once a slot finishes with cached state."""
        import queue
        from serve.engine.process import AdmissionQueue

        e = ProcessEngine("missing-executable", [], lazy=True)
        e.ctl = threading.Lock()
        e.slot_cv = threading.Condition()
        e.admission = AdmissionQueue()
        e.slot_ends = 0
        e.batch = 2
        e.max_context = 4096
        e.info = {"slot0_solo": 1}
        e.gen = 1
        e.slot_busy = [True, True]
        e.slot_held = [0, 0]
        e.slot_epoch = [0, 0]
        e.slot_used = [1.0, 2.0]   # slot 0 looks older; without refreshed PMATCH slot 0 would be chosen
        e.slot_order = [0, 1]
        e.slot_owner = {}
        e.slot_thread = [None, None]
        e.slot_q = [queue.Queue(), queue.Queue()]
        e.slot_live = [None, None]
        e.waiting = 0
        e.ctl_epoch = 0
        e._yielded = None

        sent = []
        meet_calls = [0]
        e._send = sent.append
        e.alive = lambda: True
        e.eos_ids = lambda: set()
        e._hold_prompt = lambda ids, emb: (1, len(ids))

        def fake_meet(handle, born):
            meet_calls[0] += 1
            return [0, 0] if meet_calls[0] == 1 else [0, 50]

        def fake_take_control(cancel, prompt_size, after_epoch=None):
            e.ctl.acquire()
            if False:
                yield None
            return True

        def fake_control(cancel, on_tok, **kw):
            e._ctl_result = ("badm", False, False)
            if False:
                yield None

        e._meet = fake_meet
        e._take_control = fake_take_control
        e._control = fake_control

        def finish_slots():
            time.sleep(0.05)
            # Both slots become idle; slot 1 now holds a matching 50-token prefix
            e._hold(0, 0)
            e._hold(1, 50)
            with e.slot_cv:
                e.slot_busy[0] = False
                e.slot_busy[1] = False
                e.slot_cv.notify_all()

        t = threading.Thread(target=finish_slots)
        t.start()
        cancel = threading.Event()
        list(e._generate_batched(list(range(60)), {"handle": 1, "gen": 1}, 60, 4, {}, cancel, None, None, None))
        t.join(5)
        self.assertEqual(meet_calls[0], 2)
        bgen = [s for s in sent if s.startswith("BGEN ")]
        self.assertEqual(len(bgen), 1, sent)
        self.assertTrue(bgen[0].startswith("BGEN 1 "), bgen)

    def test_release_slot_when_done_waits_for_bdone_when_not_cancelled(self):
        """A non-cancelled early exit waits past BDONE_WAIT_S so the slot is idle and cached before Pass 2 runs PMATCH."""
        import queue

        e = ProcessEngine("missing-executable", [], lazy=True)
        e.slot_cv = threading.Condition()
        e.slot_q = [queue.Queue()]
        e.slot_busy = [True]
        e.slot_held = [0]
        e.slot_epoch = [0]
        e.slot_drafts = [None]
        e.wlock = threading.Lock()
        e._send = lambda line, **kw: None
        e.alive = lambda: True

        def send_bdone():
            time.sleep(0.15)
            e.slot_q[0].put("BDONE 0 10 cancel 1.0")

        t = threading.Thread(target=send_bdone)
        t.start()
        cancel = threading.Event()
        f = e._release_slot_when_done(0, prompt_size=32, wait_s=0.02, cancel=cancel)
        t.join(5)
        self.assertIsNotNone(f)
        self.assertFalse(e.slot_busy[0])
        self.assertEqual(e.slot_held[0], 41)

    def test_old_slot_drain_cannot_update_a_restarted_engine(self):
        for held, terminal in (([42], None), ([42], "BDONE 0 10 cancel 1.0 1 2"), ([], None)):
            with self.subTest(held=held, terminal=terminal):
                e = ProcessEngine("unused", [], lazy=True)
                e.wlock = threading.Lock()
                e.gen = 1
                e._send = mock.Mock()
                old_q = mock.Mock()
                e.slot_q, e.slot_busy = [old_q], [True]
                e.slot_held, e.slot_epoch = [4], [1]

                def get(timeout):
                    with e.slot_cv:
                        e.gen = 2
                        e.slot_q, e.slot_busy = [mock.Mock() for _ in held], [True] * len(held)
                        e.slot_held, e.slot_epoch = list(held), [7] * len(held)
                        e.slot_drafts = {}
                    return terminal

                old_q.get.side_effect = get
                self.assertIsNone(e._release_slot_when_done(0, wait_s=1, born=1))
                self.assertEqual(e.slot_held, held)
                self.assertEqual(e.slot_epoch, [7] * len(held))
                self.assertEqual(e.slot_busy, [True] * len(held))
                self.assertEqual(e.slot_drafts, {})

    def test_budget_capped_pass_drains_natural_bdone_without_bstop(self):
        """When a thinking-budget pass is capped at max_new=budget, Service drains natural BDONE instead of sending BSTOP."""
        tok = ByteTokenizer()
        tpl = ChatTemplate.from_file(Path(__file__).resolve().parents[2] / "serve/chat_template.jinja")
        closed_early = []
        passes = []

        class CapEngine:
            max_context = 4096
            last = None

            def generate(self, prompt, max_new, sampling, cancel, session=None, **kw):
                passes.append(max_new)
                done = False
                try:
                    if len(passes) == 1:
                        # Emit exactly max_new reasoning tokens (no </think>) and finish cleanly
                        for b in b"a" * max_new:
                            yield b
                        done = True
                    else:
                        for b in b"final answer":
                            yield b
                        yield 257
                        done = True
                finally:
                    if not done:
                        closed_early.append(len(passes))

        svc = Service(CapEngine(), tok, tpl)
        cancel = threading.Event()
        ids = svc.encode_prompt([{"role": "user", "content": "hi"}], None, {"enable_thinking": True})
        events = [ev for kind, ev in svc.run(ids, True, None, 64,
                                             {"temperature": 0.0, "reasoning_budget_tokens": 5},
                                             cancel) if kind == "event"]
        self.assertNotIn(1, closed_early, "capped pass 1 should drain natural BDONE without early gen.close()")
        self.assertEqual(passes[0], 5)
        self.assertGreaterEqual(len(passes), 2)
        self.assertIn("final answer", "".join(ev.text for ev in events if ev.kind == "content"))

    def test_continuation_pass_tells_the_engine_where_the_reply_begins(self):
        """A pass that continues the reply (the thinking budget closed) names the first prompt's length, so the engine takes
        no turn checkpoint inside the reply: it would push the turn boundary the chat's next turn needs out of a chain of one."""
        tok = ByteTokenizer()
        tpl = ChatTemplate.from_file(Path(__file__).resolve().parents[2] / "serve/chat_template.jinja")
        seen = []

        class Engine:
            max_context = 4096
            last = None

            def generate(self, prompt, max_new, sampling, cancel, session=None, **kw):
                seen.append((len(prompt), dict(sampling or {}).get(REPLY_KEY)))
                if len(seen) == 1:
                    yield from b"a" * max_new
                else:
                    yield from b"final answer"
                    yield 257

        svc = Service(Engine(), tok, tpl)
        ids = svc.encode_prompt([{"role": "user", "content": "hi"}], None, {"enable_thinking": True})
        list(svc.run(ids, True, None, 64, {"temperature": 0.0, "reasoning_budget_tokens": 5}, threading.Event()))
        self.assertEqual(seen[0], (len(ids), None))
        self.assertGreaterEqual(len(seen), 2)
        self.assertTrue(all(reply == len(ids) for _, reply in seen[1:]), seen)
        self.assertGreater(seen[1][0], len(ids))

    def test_reply_key_reaches_the_engine_line(self):
        from serve.engine.process import ProcessEngine
        self.assertIn(" reply=37", ProcessEngine.sampling_keys({REPLY_KEY: 37}))
        self.assertNotIn("reply=", ProcessEngine.sampling_keys({}))


class ConcurrencyLifecycleResources(unittest.TestCase):
    """Regression coverage for batch admission locking, ProcessEngine FD/EOF handling, _vram_command, and slot room."""

    def test_batch_admission_blocks_unload_sleep_and_vram_during_ensure_loaded(self):
        from serve.engine.errors import EngineStartError
        from serve.engine.mock import MockEngine

        tok = ByteTokenizer()
        tpl = ChatTemplate.from_file(Path(__file__).resolve().parents[2] / "serve/chat_template.jinja")
        entered, release = threading.Event(), threading.Event()
        fail_load = [False]
        unloads = []

        class BatchEngine(MockEngine):
            def __init__(self):
                super().__init__(tok, "ok", max_context=4096, batch=2)
                self.ctl = threading.Lock()
                self.up = False

            def alive(self):
                return self.up

            def can_sleep(self):
                return True

            def sleep(self, ram_check=None, timeout=120.0):
                return {}

            def unload(self):
                unloads.append(1)
                self.up = False

            def vram(self, reserve_mib):
                return {"reserve_mib": reserve_mib, "vram_free_mib": 1000, "expert_slots": 1}

            def restart(self, tries=3):
                entered.set()
                release.wait(5)
                if fail_load[0]:
                    raise EngineStartError("boom", None)
                self.up = True

        eng = BatchEngine()
        svc = Service(eng, tok, tpl)
        ids = svc.encode_prompt([{"role": "user", "content": "hi"}], None, {})
        observed = {}

        # 1) During ensure_loaded() (even if fifo were free), live_reqs & status["busy"] are already set atomically.
        def run_req():
            for _ in svc.run(ids, False, None, 16, {}, threading.Event()):
                pass

        t = threading.Thread(target=run_req, daemon=True)
        t.start()
        self.assertTrue(entered.wait(5))
        with svc.status_lock:
            observed["live"] = len(svc.live_reqs)
            observed["busy"] = svc.status.get("busy")
            observed["queued"] = svc.status.get("queued")
        self.assertEqual(observed, {"live": 1, "busy": True, "queued": 0})
        self.assertEqual(svc.unload(), "busy")
        self.assertEqual(svc.sleep(), "busy")
        with svc.vram_cv:
            svc.vram_queued = {"reserve_mib": 512}
        self.assertIsNone(svc._apply_vram(0))
        with svc.vram_cv:
            svc.vram_queued = None
        release.set()
        t.join(10)
        self.assertEqual(unloads, [])
        self.assertEqual(svc.requests_done, 1)

        # 2) If ensure_loaded() fails, live_reqs and busy are cleaned up and no bogus history entry is recorded.
        eng.up = False
        fail_load[0] = True
        entered.clear()
        release.set()
        with self.assertRaises(EngineStartError):
            list(svc.run(ids, False, None, 16, {}, threading.Event()))
        with svc.status_lock:
            self.assertEqual(svc.live_reqs, {})
            self.assertFalse(svc.status.get("busy"))
            self.assertEqual(svc.status.get("queued"), 0)
        self.assertEqual(svc.requests_done, 1)
        self.assertEqual(len(svc.history), 1)

    def test_unload_acquires_ctl_and_checks_live_reqs_in_batch_mode(self):
        from serve.engine.mock import MockEngine

        tok = ByteTokenizer()
        tpl = ChatTemplate.from_file(Path(__file__).resolve().parents[2] / "serve/chat_template.jinja")
        unloads = []

        class BatchEngine(MockEngine):
            def __init__(self):
                super().__init__(tok, "ok", max_context=4096, batch=2)
                self.ctl = threading.Lock()
                self.up = True

            def alive(self):
                return self.up

            def unload(self):
                unloads.append(1)
                self.up = False

        eng = BatchEngine()
        svc = Service(eng, tok, tpl)
        with eng.ctl:
            self.assertEqual(svc.unload(), "busy")
        self.assertEqual(unloads, [])
        with svc.status_lock:
            svc.live_reqs[1] = ({"busy": True}, [])
        try:
            self.assertEqual(svc.unload(), "busy")
        finally:
            with svc.status_lock:
                svc.live_reqs.clear()
        self.assertEqual(unloads, [])
        self.assertEqual(svc.unload(), "unloaded")
        self.assertEqual(unloads, [1])

    def test_pump_pushes_eof_sentinels_on_unexpected_exception(self):
        import queue

        class ExplodingStdout:
            def __iter__(self):
                yield "INFO engine=1\n"
                raise RuntimeError("unexpected pump failure")

        e = ProcessEngine("missing-executable", [], lazy=True)
        e.ended = False
        e.proc = mock.Mock(stdout=ExplodingStdout())
        e.lines = queue.Queue()
        e.prompt_q = queue.Queue()
        e.trace_q = queue.Queue()
        e.slot_q = [queue.Queue(), queue.Queue()]
        e.log = None
        with self.assertRaisesRegex(RuntimeError, "unexpected pump failure"):
            e._pump()
        self.assertTrue(e.ended)
        self.assertIsNone(e.lines.get_nowait())
        self.assertIsNone(e.prompt_q.get_nowait())
        self.assertIsNone(e.trace_q.get_nowait())
        for q in e.slot_q:
            self.assertIsNone(q.get_nowait())

    def test_pump_lines_closes_stream_on_eof_and_error(self):
        import io
        from serve.engine.process import pump_lines

        s1 = io.StringIO("a\nb\n")
        seen = []
        pump_lines(s1, seen.append)
        self.assertEqual(seen, ["a\n", "b\n"])
        self.assertTrue(s1.closed)

        class BadStream:
            closed = False

            def __iter__(self):
                raise OSError("pipe broken")

            def close(self):
                self.closed = True

        s2 = BadStream()
        pump_lines(s2, lambda _: None)
        self.assertTrue(s2.closed)

    def test_vram_command_retires_engine_on_timeout_and_uses_wlock(self):
        import queue
        from types import SimpleNamespace
        from serve.engine.errors import EngineDied

        stopped = []
        writes = []

        class TrackingLock:
            def __init__(self):
                self.acquired = 0

            def __enter__(self):
                self.acquired += 1
                return self

            def __exit__(self, *args):
                return False

        e = ProcessEngine("missing-executable", [], lazy=True)
        e.ended = False
        e.lines = queue.Queue()
        e.wlock = TrackingLock()
        e.proc = SimpleNamespace(
            poll=lambda: None,
            stdin=SimpleNamespace(write=writes.append, flush=lambda: None),
            kill=lambda: stopped.append("kill"),
            wait=lambda timeout=None: stopped.append("wait"),
        )
        with self.assertRaises(EngineDied):
            e._vram_command("VRAM 1024", timeout=0.05)
        self.assertEqual(writes, ["VRAM 1024\n"])
        self.assertEqual(e.wlock.acquired, 1)
        self.assertTrue(e.ended)
        self.assertIn("VRAM command timed out", e.silent_note)
        self.assertEqual(stopped, ["kill", "wait"])

    def test_bgen_does_not_overflow_when_slot_room_exhausted(self):
        import queue
        from serve.engine.process import AdmissionQueue, SLOT_MARGIN

        e = ProcessEngine("missing-executable", [], lazy=True)
        e.ctl = threading.Lock()
        e.slot_cv = threading.Condition()
        e.admission = AdmissionQueue()
        e.slot_ends = 0
        e.batch = 2
        e.max_context = 64
        e.info = {"slot0_solo": 1}
        e.gen = 1
        e.slot_busy = [False, False]
        e.slot_held = [0, 0]
        e.slot_epoch = [0, 0]
        e.slot_used = [0.0, 0.0]
        e.slot_order = [0, 1]
        e.slot_owner = {}
        e.slot_thread = [None, None]
        e.slot_q = [queue.Queue(), queue.Queue()]
        e.waiting = 0
        e.ctl_epoch = 0
        e._yielded = None
        sent = []
        e._send = sent.append
        e.alive = lambda: True
        e.eos_ids = lambda: set()
        e._meet = lambda handle, born: [0, 0]

        def fake_take_control(cancel, prompt_size, after_epoch=None):
            e.ctl.acquire()
            if False:
                yield None
            return True

        e._take_control = fake_take_control
        # Prompt leaves 0 tokens of room in the slot: must raise ValueError, NOT send BGEN <slot> 1.
        prompt_len = e.max_context - SLOT_MARGIN
        with self.assertRaisesRegex(ValueError, "leaves no room"):
            list(e._generate_batched(list(range(prompt_len)), {"handle": 1, "gen": 1},
                                     prompt_len, 4, {}, threading.Event(), None, None, None))
        self.assertEqual([s for s in sent if s.startswith("BGEN ")], [])
        self.assertFalse(any(e.slot_busy))
        self.assertTrue(e.ctl.acquire(blocking=False))
        e.ctl.release()

    def test_init_failure_and_close_close_all_fds_independently(self):
        import io
        from serve.engine.errors import EngineStartError

        class FailingClose:
            def __init__(self):
                self.called = False

            def close(self):
                self.called = True
                raise OSError("bad fd")

        # 1) close() still closes stderr and log and clears proc even if stdout.close() raises OSError.
        e = ProcessEngine("missing-executable", [], lazy=True)
        proc = mock.Mock()
        proc.stdin = FailingClose()
        proc.stdout = FailingClose()
        proc.stderr = io.StringIO()
        proc.poll.return_value = 0
        log_fp = io.StringIO()
        e.proc = proc
        e.log = log_fp
        e.close()
        self.assertTrue(proc.stdin.called)
        self.assertTrue(proc.stdout.called)
        self.assertTrue(proc.stderr.closed)
        self.assertTrue(log_fp.closed)
        self.assertIsNone(e.proc)
        self.assertIsNone(e.log)

        # 2) __init__ failure path closes stdin, stdout, stderr, and log even when wait() times out.
        with tempfile.TemporaryDirectory() as d:
            log_path = Path(d) / "eng.log"
            fake_proc = mock.Mock()
            fake_proc.stdin = FailingClose()
            fake_proc.stdout = io.StringIO("")  # immediate EOF -> max_context stays 0
            fake_proc.stderr = io.StringIO()
            fake_proc.wait.side_effect = subprocess.TimeoutExpired("basalt", 5)
            with mock.patch("serve.engine.process.lifeline.popen", return_value=fake_proc), \
                    mock.patch("serve.engine.process.narrate_start", lambda *a, **k: None):
                with self.assertRaises(EngineStartError):
                    ProcessEngine("basalt", [], log=str(log_path))
            self.assertTrue(fake_proc.stdin.called)
            self.assertTrue(fake_proc.stdout.closed)
            self.assertTrue(fake_proc.stderr.closed)
            # On Windows, unlinking log_path also proves the log file handle was closed.
            log_path.unlink()

    def test_may_go_solo_blocked_while_another_request_is_admitting_or_queued(self):
        from serve.engine.slots import AdmissionQueue

        e = ProcessEngine("missing-executable", [], lazy=True)
        e.ctl = threading.Lock()
        e.slot_cv = threading.Condition()
        e.admission = AdmissionQueue()
        e.waiting = 0
        e.admitting = 0
        e.wait_lens = []
        e.ctl_epoch = 0
        e.info = {"slot_cache": 1}
        e.slot_busy = [True, False]
        e.alive = lambda: True

        self.assertTrue(e._may_go_solo(64, 0, None))
        # _take_control transitions waiting -> admitting atomically before attach()/PMATCH runs.
        gen = e._take_control(threading.Event(), 10)
        with self.assertRaises(StopIteration) as cm:
            next(gen)
        self.assertTrue(cm.exception.value)
        self.assertEqual((e.waiting, e.admitting), (0, 1))
        self.assertFalse(e._may_go_solo(64, 0, None))
        e._release_control()
        self.assertEqual(e.admitting, 0)
        self.assertTrue(e._may_go_solo(64, 0, None))
        # A waiter queued in AdmissionQueue also blocks _may_go_solo.
        ticket = e.admission.join()
        try:
            self.assertFalse(e._may_go_solo(64, 0, None))
        finally:
            e.admission.leave(ticket)
        self.assertTrue(e._may_go_solo(64, 0, None))

    def test_batch_watchdogs_kill_hung_child_on_silence(self):
        import io
        import queue
        from types import SimpleNamespace
        from serve.engine.errors import EngineSilent
        from serve.engine.slots import AdmissionQueue

        def make_hung():
            killed = []
            e = ProcessEngine("missing-executable", [], lazy=True)
            e.ended = False
            e.silence_s = 0.08
            e.batch = 2
            e.max_context = 4096
            e.info = {"slot0_solo": 1}
            e.gen = 1
            e.ctl = threading.Lock()
            e.slot_cv = threading.Condition()
            e.admission = AdmissionQueue()
            e.slot_ends = 0
            e.prompt_lock = threading.Lock()
            e.wlock = threading.Lock()
            e.lines = queue.Queue()
            e.prompt_q = queue.Queue()
            e.slot_q = [queue.Queue(), queue.Queue()]
            e.slot_busy = [False, False]
            e.slot_held = [0, 0]
            e.slot_epoch = [0, 0]
            e.slot_used = [0.0, 0.0]
            e.slot_order = [0, 1]
            e.slot_owner = {}
            e.slot_thread = [None, None]
            e.waiting = 0
            e.admitting = 0
            e.wait_lens = []
            e.ctl_epoch = 0
            e._ctl_mode = "batch"
            e._ctl_erred = False
            e._yielded = None
            e.proc = SimpleNamespace(
                poll=lambda: 1 if killed else None,
                stdin=io.StringIO(),
                kill=lambda: killed.append("kill"),
                wait=lambda timeout=None: killed.append("wait"),
            )
            return e, killed

        # 1) _control() silence watchdog
        e, killed = make_hung()
        with self.assertRaises(EngineSilent):
            list(e._control(threading.Event(), lambda t: None, prompt_len=0))
        self.assertEqual(killed, ["kill", "wait"])
        self.assertTrue(e.ended)

        # 2) _hold_prompt() silence watchdog releases prompt_lock
        e, killed = make_hung()
        with self.assertRaises(EngineSilent):
            e._hold_prompt([1, 2, 3], None)
        self.assertEqual(killed, ["kill", "wait"])
        self.assertTrue(e.prompt_lock.acquire(blocking=False))
        e.prompt_lock.release()

        # 3) _drain_control() / _meet() timeout kills still-alive child
        e, killed = make_hung()
        with self.assertRaises(EngineSilent):
            e._meet(1, born=1)
        self.assertEqual(killed, ["kill", "wait"])
        self.assertTrue(e.ended)

        # 4) batch slot loop (slot_q.get) silence watchdog clears slot_busy and kills child
        e, killed = make_hung()
        e._meet = lambda handle, born: [0, 0]

        def fake_control(cancel, on_tok, **kw):
            on_tok(42)
            e._ctl_result = ("badm", True, False)
            if False:
                yield None

        e._control = fake_control
        with self.assertRaises(EngineSilent):
            list(e._generate_batched([1, 2, 3], {"handle": 1, "gen": 1}, 3, 8, {},
                                     threading.Event(), None, None, None))
        self.assertEqual(killed, ["kill", "wait"])
        self.assertFalse(any(e.slot_busy))

    def test_badm_zero_carries_multi_run_metrics(self):
        """A request finishing on BADM <slot> 0 after a solo run keeps first reused, summed read_ms, and draft counts."""
        import io
        import queue
        from types import SimpleNamespace
        from serve.engine.slots import AdmissionQueue

        e = ProcessEngine("missing-executable", [], lazy=True)
        e.ended = False
        e.batch = 2
        e.max_context = 4096
        e.info = {}
        e.gen = 1
        e.ctl = threading.Lock()
        e.slot_cv = threading.Condition()
        e.admission = AdmissionQueue()
        e.slot_ends = 0
        e.wlock = threading.Lock()
        e.lines = queue.Queue()
        e.slot_q = [queue.Queue(), queue.Queue()]
        e.slot_busy = [False, False]
        e.slot_held = [0, 0]
        e.slot_epoch = [0, 0]
        e.slot_used = [0.0, 0.0]
        e.slot_order = [0, 1]
        e.slot_owner = {}
        e.slot_thread = [None, None]
        e.waiting = 0
        e.admitting = 0
        e.wait_lens = []
        e.ctl_epoch = 0
        e._yielded = None
        e.proc = SimpleNamespace(poll=lambda: None, stdin=io.StringIO())
        e.eos_ids = lambda: {257}
        e._meet = lambda handle, born: [0, 0]

        run = [0]

        def fake_control(cancel, on_tok, **kw):
            run[0] += 1
            if run[0] == 1:
                # Solo run: cold prompt (reused=0, prompt_ms=500.0), 3 drafts accepted / 6 offered, 2 windows, cancelled
                on_tok(65)
                e._parse_done("DONE 1 100 500.0 10.0 cancel 3 6 0 0 0 0 0 0.0 100 0 2")
                e._ctl_result = ("done", None)
            else:
                # Batch admission finishes on its admission token (EOS): engine reports full prompt reused & 0.4ms read
                on_tok(257)
                e._parse_done("DONE 1 101 0.4 2.0 stop 0 0 100 0 0 0 0 0.0 1 0 1")
                e._ctl_result = ("badm", False, False)
            if False:
                yield None

        e._control = fake_control
        tokens = list(e._generate_batched(list(range(100)), {"handle": 1, "gen": 1}, 100, 16, {},
                                          threading.Event(), None, None, None))
        self.assertEqual(tokens, [65, 257])
        self.assertEqual(e.last["reused"], 0)
        self.assertAlmostEqual(e.last["prompt_ms"], 500.4, places=2)
        self.assertEqual((e.last["drafts_accepted"], e.last["drafts_offered"], e.last["windows"]), (3, 6, 3))
        self.assertFalse(any(e.slot_busy))


if __name__ == "__main__":
    unittest.main()
