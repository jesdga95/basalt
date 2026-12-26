"""Fake batching engine script shared by parallel serving tests."""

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
prefix = "--prefix" in args
CH = 4096 if s0 or prefix else 32
prefill_gate = threading.Event()
if "--prefill-gate" not in args:
    prefill_gate.set()
prefill_result = "ok"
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
def cached_head(ids, held):
    shared = lcp(ids, held)
    return shared if shared >= 2048 or shared >= min(len(ids) - 1, len(held)) else 0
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
    while len(prompts) >= 64 + 4 * fit:
        prompts.pop(next(iter(prompts)))
    prompts[hseq] = pids
    print(f"PROMPT {hseq} {len(pids)}", flush=True)
def reader():
    global prefill_result
    rd = sys.stdin.buffer
    while True:
        raw = rd.readline()
        if not raw:
            break
        l = raw.decode().strip()
        if l == "STOP":
            stop.set()
            continue
        if l.startswith("PREFILL "):
            prefill_result = l.split()[1]
            if prefill_result == "hold":
                prefill_gate.clear()
            else:
                prefill_gate.set()
            continue
        if l.startswith("LEFT "):          # what the slots hold of the prompt, up to a checkpoint anywhere
            pids = prompts.get(int(l.split()[1]), [])
            if "--left" in args:
                print(f"LEFT {l.split()[1]} {max((min(lcp(h, pids), len(pids) - 1) for h in list(held_slot.values())), default=0)}", flush=True)
            continue
        if l.startswith("PHEAD "):
            f = l.split()
            own = prompts.get(int(f[1]), [])
            pairs = [f"{h}:{lcp(own, prompts.get(int(h), []))}" for h in f[2].split(",")] if len(f) > 2 else []
            print("PHEAD " + f[1] + (" " + " ".join(pairs) if pairs else ""), flush=True)
            continue
        if l.startswith("PFREE "):
            prompts.pop(int(l.split()[1]), None)
            if log:
                open(args[args.index("--log") + 1] + ".free", "a").write("PFREE\n")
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
print("INFO engine=0.0.1" + (" text_prompt=1" if fit >= 2 or prefix and fit == 1 else "") +
      (f" batch_slots={fit}" if fit >= 2 or prefix and fit == 1 else "") +
      (" slot_cache=1" if "--slotcache" in args else "") + (" slot0_solo=1" if s0 else "") +
      (" solo_any_slot=1" if s0 and "--soloany" in args else "") + (" continuous=1" if "--continuous" in args else ""), flush=True)
if prefix:
    print("INFO prefix_min=2048", flush=True)
if "--left" in args:
    print("INFO left=1", flush=True)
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
        reused = min(max([cached_head([int(x) for x in ids], h) for h in held], default=0), len(ids) - 1) if keep else 0
        if s0:
            src = [sstore.get(slot, [])] if slot is not None else list(sstore.values())
            reused = min(max([lcp([int(x) for x in ids], h) for h in src], default=0), len(ids) - 1)
        stop.clear()
        if prefix:
            if log:
                log.write(f"READ {f[-1]} {len(ids)} {reused}\n"); log.flush()
            while not prefill_gate.wait(0.01) and not stop.is_set():
                pass
            result, prefill_result = prefill_result, "ok"
            if result == "error":
                print("ERR prompt prefill failed", flush=True)
                continue
            if result == "wait" and bslot is not None:
                if log:
                    log.write(f"BWAIT {slot}\n"); log.flush()
                print(f"BWAIT {slot}", flush=True)
                continue
        # the prompt read: CH tokens a chunk, a PP line each; a BYIELD <s> gives way at a chunk boundary
        given = None
        for q in range(CH * (reused // CH + 1) if s0 or prefix else CH, len(ids) - 1, CH):
            if prefix and stop.is_set():
                break
            time.sleep(STEP / 2)
            if not nopp:
                print(f"PP {q} {len(ids)} 1 1", flush=True)
            queued = []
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
                    queued.append(l2)
            for l2 in queued:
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
            if prefix and keep:
                held.append([int(x) for x in ids][:given[1]])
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
        if keep and out:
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
