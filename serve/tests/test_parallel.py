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
print("INFO engine=0.0.1" + (" text_prompt=1" if fit >= 2 else "") + (f" batch_slots={fit}" if fit >= 2 else "") +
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

    def test_a_short_shared_head_takes_an_empty_slot(self):
        e = self.engine(4)
        e.slot_held = [9000, 0, 137000, 111000]     # three long chats share a 2400-token start; one lost its slot
        e.slot_used = [5.0, 0.0, 1.0, 2.0]
        self.assertEqual(e.pick_slot([0, 0, 2400, 2400], 135000), 1)
        self.assertEqual(e.pick_slot([0, 0, 137000, 2400], 138000), 2)     # a continuation keeps its slot
        self.assertEqual(e.pick_slot([0, 0, 2400, 0], 2500), 1)            # also when it is most of the prompt
        e.slot_cancelled = [False, False, True, False]
        self.assertEqual(e.pick_slot([0, 0, 2400, 2400], 135000), 2)       # a cancelled slot is reused as before
        e.slot_cancelled = [False] * 4
        e.slot_busy[1] = True
        self.assertEqual(e.pick_slot([0, 0, 2400, 2400], 135000), 2)       # nothing empty: the older of the two
        e.slot_busy[1] = False
        e.slot_owner = {0: "a", 1: "b", 2: "c", 3: "d"}
        self.assertEqual(e.pick_slot([0, 0, 2400, 2400], 135000), 1)       # every slot owned, no session named

    def test_an_empty_slot_waits_for_half_a_start_and_for_the_last_pass(self):
        e = self.engine(2)
        e.slot_held = [10000, 0]
        for size in (5500, 11000):
            self.assertEqual(e.pick_slot([4999, 0], size), 1)              # under half of what the slot holds
            self.assertEqual(e.pick_slot([5000, 0], size), 0)
        for meet in (1023, 1024):
            self.assertEqual(e.pick_slot([meet, 0], 11000, prefer=0), 0)   # the slot its last pass ended in
        e.slot_owner = {0: "a", 1: "b"}
        self.assertEqual(e.pick_slot([1024, 0], 11000, prefer=0), 1)       # not when another session owns it

    def test_short_chats_leave_a_long_one_alone(self):
        e = self.engine(2)
        e.slot_held, e.slot_used = [100000, 0], [1.0, 0.0]      # a long chat, then short ones with its 2,700-token start
        for size in (3500, 11000, 135000):
            self.assertEqual(e.pick_slot([2700, 0], size), 1)
        e.slot_held, e.slot_used = [100000, 3600], [1.0, 2.0]
        self.assertEqual(e.pick_slot([2700, 2700], 3500), 1)    # no slot is empty: the short chat's, though used later
        self.assertEqual(e.pick_slot([99000, 2700], 101000, turns={0}), 0)
        e.slot_held = [100000, 30000]
        self.assertEqual(e.pick_slot([2700, 2700], 3500), 0)    # two long ones: the older
        e.slot_held = [100000, 500]
        self.assertEqual(e.pick_slot([2700, 0], 3500), 1)       # a small chat without the start is cheaper too
        e.slot_held = [100000, 2000]
        self.assertEqual(e.pick_slot([49000, 1100], 50000), 0)  # not where most of the start would be read again
        e.slot_held = [22000, 0]
        self.assertEqual(e.pick_slot([4000, 0], 4600, turns={0}), 0)    # its own latest turn
        self.assertEqual(e.pick_slot([4000, 0], 4600, "s", turns={0}), 0)
        self.assertEqual(e.pick_slot([4000, 0], 4600, prefer=0), 0)
        e.slot_owner = {0: "a", 1: "b"}
        self.assertEqual(e.pick_slot([10000, 0], 21000, "s", turns={0}), 1)     # not in another session's slot
        e.slot_owner = {}
        e.slot_held = [100000, 3600]
        e.claim_slot(1, "s")
        self.assertEqual(e.pick_slot([2700, 2700], 3500, "s"), 1)       # the session's own short chat

    def test_short_chats_do_not_share_one_slot_while_another_is_empty(self):
        e = self.engine(3)
        e.slot_held, e.slot_used = [100000, 21500, 0], [1.0, 2.0, 0.0]
        self.assertEqual(e.pick_slot([20000, 20000, 0], 21500), 2)
        for start, grow in ((20000, 1900), (20000, 200), (2700, 200)):      # none empty: they part once they have grown
            e = self.engine(2)
            e.slot_held, e.slot_used = [100000, start + 100], [1.0, 2.0]
            where, size, lost = {"A": 1}, {"A": start + 100, "B": start}, 0
            for turn in range(40):
                chat = "BA"[turn % 2]
                meet = [start, start]
                if chat in where:
                    meet[where[chat]] = size[chat]
                slot = e.pick_slot(meet, size[chat] + grow)
                lost += size[chat] - meet[slot]
                size[chat] += grow
                where = {c: b for c, b in where.items() if b != slot}
                where[chat] = slot
                e.slot_held[slot], e.slot_used[slot] = size[chat], 3.0 + turn
            self.assertLess(lost, 10000)
            self.assertNotEqual(where["A"], where["B"])
        e = self.engine(3)
        e.slot_held, e.slot_used = [5000, 0, 100000], [1.0, 0.0, 2.0]
        e.claim_slot(0, "s")
        e.claim_slot(1, "s")
        self.assertEqual(e.pick_slot([2700, 0, 2700], 5000, "s"), 1)        # the session's own empty slot

    def test_a_kept_turn_beats_an_empty_slot(self):
        e = self.engine(2)
        e.slot_held = [22000, 0]                    # the chat came back cut to under half of what its slot holds
        self.assertEqual(e.pick_slot([10000, 0], 21000, turns={0}), 0)
        self.assertEqual(e.pick_slot([10000, 0], 21000), 1)                # a shared start alone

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


class GiveWayCancel(unittest.TestCase):
    """A prompt read that gave way and was then cancelled leaves no yield record behind, and one sent back to wait for
    KV room stays its request's own (process_batch.py)."""

    def engine(self, slot_busy, picked, yielded):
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
        e.slot_busy = list(slot_busy)
        e.slot_held = [0, 0]
        e.slot_epoch = [0, 0]
        e.slot_used = [1.0, 0.0]
        e.slot_order = [0, 1]
        e.slot_owner = {}
        e.slot_thread = [None, None]
        e.slot_q = [queue.Queue(), queue.Queue()]
        e.slot_live = [None, None]
        e.waiting = 0
        e.ctl_epoch = 0
        e._yielded = None
        self.sent = []
        e._send = self.sent.append
        e.alive = lambda: True
        e.eos_ids = lambda: set()
        e._hold_prompt = lambda ids, emb: (1, len(ids))
        e._meet = lambda handle, born: ([0, 0], set())

        def take_control(cancel, prompt_size, after_epoch=None):
            e.ctl.acquire()
            if False:
                yield None
            return True

        def control(cancel, on_tok, **kw):
            e._yielded = yielded              # YIELDED <slot> <tokens> from the engine
            cancel.set()                      # and the client closed while the read waited to resume
            e._ctl_result = ("cancel", False)
            if False:
                yield None

        e._take_control = take_control
        e._control = control
        e.pick_slot = lambda meet, size, session=None, pin_session=False, turns=None, prefer=None: picked
        return e

    def test_first_admission_notices_a_prompt_being_submitted(self):
        for busy, waiting, incoming in [(False, 0, True), (False, 0, False), (True, 0, True), (False, 1, False)]:
            with self.subTest(busy=busy, waiting=waiting, incoming=incoming):
                e = self.engine([busy, False], 1, None)
                e.info["continuous"] = 1
                e.waiting = waiting
                if incoming:
                    e.prompt_lock.acquire()
                    self.addCleanup(e.prompt_lock.release)
                list(e._generate_batched([1, 2], {"handle": 1, "gen": 1}, 2, 4, {}, threading.Event(), None, None, None))
                command, = [x for x in self.sent if x.startswith("BGEN ")]
                self.assertEqual(" more=1" in command, bool(waiting or (incoming and not busy)))

    def test_a_given_way_read_that_is_cancelled_clears_its_yield(self):
        """The read gave way, the client left: `_yielded` is cleared, so the next admission is its own."""
        e = self.engine([True, False], 1, (1, 40))
        cancel = threading.Event()
        list(e._generate_batched(list(range(60)), {"handle": 1, "gen": 1}, 60, 4, {}, cancel, None, None, None))
        self.assertIsNone(e._yielded, "the cancelled read's yield was left for the next admission")
        self.assertEqual([x.split()[:2] for x in self.sent if x.startswith("BGEN ")], [["BGEN", "1"]], self.sent)

    def test_a_request_sent_back_to_wait_holds_its_prompt_again_before_freeing_the_old_one(self):
        """BWAIT, then room: the engine holds the prompt under a new handle before the old one is freed, so a read of it
        that gave way in a slot passes to the new handle instead of being let go."""
        e = self.engine([False, False], 1, None)
        handles = iter(range(2, 10))
        runs = iter([("wait",), ("cancel", False)])

        def hold_prompt(ids, emb):
            h = next(handles)
            self.sent.append(f"HOLD {h}")
            return h, len(ids)

        def control(cancel, on_tok, **kw):
            e._ctl_result = next(runs)        # BWAIT first, then the client closes during the second admission
            if e._ctl_result[0] == "cancel":
                cancel.set()
            if False:
                yield None

        e._hold_prompt = hold_prompt
        e._control = control
        cancel = threading.Event()
        list(e._generate_batched(list(range(60)), {"handle": 1, "gen": 1}, 60, 4, {}, cancel, None, None, None))
        self.assertEqual([x.split()[-1] for x in self.sent if x.startswith("BGEN ")], ["#1", "#2"], self.sent)
        self.assertLess(self.sent.index("HOLD 2"), self.sent.index("PFREE 1"), self.sent)


class ParallelCase(unittest.TestCase):
    """The real ProcessEngine and Service over HTTP, the fake engine behind them."""

    def start(self, slots, fit=None, slot_cache=False, fail=False, ready=None, multi=None, drafts=False, counts=False,
              nopp=False, reuse=False, slot0_solo=False, solo_any=False, pms=False, windows=False, bwait=0,
              continuous=False, share_head=False):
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

    def chat(self, text, max_tokens=64):
        body = {"model": "basalt", "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, "reasoning_effort": "none"}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode())

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=10) as r:
            return json.loads(r.read().decode())


class ParallelService(ParallelCase):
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
        concurrency = self.get("/v1/status")["concurrency"]
        self.assertEqual((concurrency["requested"], concurrency["serving"]), (4, 2))
        info = self.get("/metrics")["engine"]
        self.assertEqual((info["batch_slots_asked"], info["batch_slots_granted"]), (4, 2))
        self.assertNotIn("batch_slots_reason", info)   # an engine that gives only the count

    def test_metrics_replace_the_slot_decision_on_restart(self):
        self.start(4)
        script = Path(self.tmp.name) / "fake_engine.py"
        real = subprocess.Popen
        with mock.patch.object(subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            script.write_text('import sys\nsys.argv.extend(["--fit", "0"])\n'
                              'print("INFO batch_slots_reason=whole_context_slot_does_not_fit batch_slots_cuda=1 '
                              'batch_slots_needed_mib=16919 batch_slots_free_mib=14621")\n' + FAKE_BATCH, encoding="utf-8")
            self.engine.restart()
            m = self.get("/metrics")
            self.assertEqual(m["live"]["slots"]["total"], 1)
            self.assertEqual({k: v for k, v in m["engine"].items() if k.startswith("batch_slots")},
                             {"batch_slots_asked": 4, "batch_slots_granted": 1,
                              "batch_slots_reason": "whole_context_slot_does_not_fit", "batch_slots_cuda": 1,
                              "batch_slots_needed_mib": 16919, "batch_slots_free_mib": 14621})
            script.write_text(FAKE_BATCH, encoding="utf-8")
            self.engine.restart()
            m = self.get("/metrics")
            self.assertEqual(m["live"]["slots"]["total"], 4)
            self.assertEqual({k: v for k, v in m["engine"].items() if k.startswith("batch_slots")},
                             {"batch_slots_asked": 4, "batch_slots_granted": 4, "batch_slots": 4})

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

    def test_a_read_that_gave_way_finishes_before_another_long_one_starts(self):
        """Two long prompts and short ones: each short one interrupts the read that runs, and the second long read
        starts once the first has ended."""
        self.start(4, nopp=True)
        first, second = "aaaa " * 600, "bbbb " * 700
        out, errors = {}, []

        def go(t):
            try:
                out[t] = self.chat(t, max_tokens=16)["choices"][0]["message"]["content"]
            except Exception as e:   # noqa: BLE001 - reported below
                errors.append(e)
        threads = []
        for t, delay in ((first, 0.0), (second, 0.2), ("short one", 0.2), ("short two", 0.4)):
            time.sleep(delay)
            threads.append(threading.Thread(target=go, args=(t,)))
            threads[-1].start()
        for th in threads:
            th.join(30)
        self.assertEqual(errors, [])
        self.assertEqual(sorted(out.values()), ["ok, done."] * 4)
        log = self.log.read_text().splitlines()
        self.assertTrue(any(x.startswith("YIELD ") for x in log), log)
        longs = [n for n in (int(x.split()[2]) for x in log if x.startswith("BGEN")) if n > 1000]
        self.assertEqual(longs, sorted(longs), log)     # every run of the first (shorter) one, then the second's
        self.assertFalse(any(self.engine.slot_busy))

    def control_order(self, waiters):
        """`waiters`: (name, prompt length, gave way); all wait for the control lines -> the order they get them in"""
        e, order = self.engine, []

        def take(name, plen, gave_way):
            for _ in e._take_control(threading.Event(), plen, after_epoch=e.ctl_epoch if gave_way else None):
                pass
            order.append(name)
            e._release_control()
        threads = [threading.Thread(target=take, args=w) for w in waiters]
        with e.ctl:
            for th in threads:
                th.start()
            deadline = time.time() + 10
            while len(e.wait_lens) < len(waiters) and time.time() < deadline:
                time.sleep(0.01)
        for th in threads:
            th.join(20)
        self.assertFalse(any(th.is_alive() for th in threads))
        self.assertEqual((e.waiting, e.wait_lens), (0, []))
        return order

    def test_a_read_that_gave_way_is_passed_only_by_much_shorter_ones(self):
        self.start(2)
        self.assertEqual(self.control_order([("long", 3000, False), ("gave way", 2800, True), ("short", 100, False)]),
                         ["short", "gave way", "long"])
        # the short request it gave way to has left: it does not wait for the long one instead
        self.assertEqual(self.control_order([("long", 3000, False), ("gave way", 2800, True)]), ["gave way", "long"])
        # more than half its length: it waits for the read
        self.assertEqual(self.control_order([("medium", 1500, False), ("gave way", 2800, True)]), ["gave way", "medium"])
        # a longer read that gave way lets one under half its length pass, also when that one gave way itself
        self.assertEqual(self.control_order([("gave way", 2800, True), ("half", 1200, True), ("new", 1300, False)]),
                         ["half", "new", "gave way"])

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


class SessionAffinity(PickSlot):
    """A session header keeps a conversation in its own slot, so the next turn continues the K/V already there."""

    def test_a_client_can_omit_the_replys_thinking(self):
        e = self.engine(3)
        e.claim_slot(0, "s")
        e.claim_slot(2, "s")
        e._send = lambda line: None
        # The same length can be the latest turn of one slot and a shared system prompt of another.
        e._drain_control = lambda *a, **kw: "PMATCH 1 1216:1400 0:0 1216:7000:turn"
        meet, turns = e._meet(1, born=1)
        self.assertEqual(e.pick_slot(meet, 1250, "s", turns=turns), 2)
        self.assertEqual(e.slot_held, [1400, 0, 7000])
        self.assertEqual(e.pick_slot(meet, 1250, "other", turns=turns), 1)
        self.assertEqual(e.pick_slot(meet, 1250, turns=turns), 1)
        self.assertEqual(e.pick_slot(meet, 1250, "s"), 1)  # a different prompt with only the shared head
        self.assertEqual(e.pick_slot([1216, 0, 0], 1250, "s", turns=turns), 1)  # the slot changed

    def test_a_move_off_the_sessions_slot_is_logged(self):
        # #2885: a turn that parts from its own slot inside the slot's last reply, with no turn checkpoint there, goes
        # to an empty slot and reads everything again; the server log says so and why.
        e = self.engine(3)
        e.claim_slot(0, "s")
        e._send = lambda line: None
        e._drain_control = lambda *a, **kw: "PMATCH 1 584157:585600 0:0 0:0"
        meet, turns = e._meet(1, born=1)
        self.assertEqual(e.pick_slot(meet, 587182, "s", turns=turns), 1)
        # the engine marks the slot's turn when the prompt keeps the chain's anchor (the user turn's end): it stays
        e._drain_control = lambda *a, **kw: "PMATCH 1 584157:585600:turn 0:0 0:0"
        meet_t, turns_t = e._meet(1, born=1)
        self.assertEqual(e.pick_slot(meet_t, 587182, "s", turns=turns_t), 0)
        self.assertIsNone(e.slot_choice_note(0, meet_t, 587182, "s", turns_t))
        note = e.slot_choice_note(1, meet, 587182, "s", turns)
        self.assertIn("slot 0 holds 584157 of them (585600 held)", note)
        self.assertIn("no turn checkpoint", note)
        self.assertIsNone(e.slot_choice_note(0, meet, 587182, "s", turns))      # its own slot: nothing to say
        e.slot_busy[0] = True
        self.assertIn("it is busy", e.slot_choice_note(1, meet, 587182, "s", turns))
        e.slot_busy[0] = False
        self.assertIsNone(e.slot_choice_note(1, meet, 587182, "t", turns))      # another session's slot: kept by design
        self.assertIsNone(e.slot_choice_note(1, [1000, 0, 0], 1050, "s"))       # a short shared head: no line
        # Another session owning a longer-matching slot must not hide bypassing this session's own matching slot.
        e2 = self.engine(3); e2.claim_slot(0, "other"); e2.claim_slot(1, "s"); e2.slot_held = [600000, 585600, 0]
        masked = e2.slot_choice_note(2, [600000, 584157, 0], 587182, "s", ())
        self.assertIn("slot 1 holds 584157 of them (585600 held)", masked)
        self.assertIn("no turn checkpoint", masked)
        e3 = self.engine(3); e3.claim_slot(0, "other"); e3.slot_held = [600000, 0, 0]
        self.assertIsNone(e3.slot_choice_note(1, [600000, 0, 0], 605000, "s", ()))
        e4 = self.engine(3); e4.claim_slot(0, "other"); e4.slot_held = [600000, 585600, 0]
        self.assertIn("slot 1 holds 584157 of them (585600 held)", e4.slot_choice_note(2, [600000, 584157, 0], 587182, None, ()))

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


if __name__ == "__main__":
    unittest.main()
