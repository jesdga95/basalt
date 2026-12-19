"""Batch slots through the fake engine: windows, drafts, cached tokens, sessions and timings."""
import json
import threading
import time
import unittest
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from serve.engine.process import ProcessEngine
from serve.tests import test_parallel


class ParallelSlots(test_parallel.ParallelCase):
    def _wait_log(self, pred, desc):
        deadline = time.monotonic() + 10
        while True:
            lines = self.log.read_text().splitlines() if self.log.exists() else []
            if any(len(p) == 4 and pred(p) for p in (line.split() for line in lines)):
                return
            if time.monotonic() >= deadline:
                self.fail(f"timed out waiting for {desc}: {lines}")
            time.sleep(0.01)

    def _admission_race(self, long_q, short_q):
        def timed(text):
            start = time.monotonic()
            reply = self.chat(text)["choices"][0]["message"]["content"]
            return reply, time.monotonic() - start

        # The background starts solo. Only send the short request once the long read is beside an active slot.
        with ThreadPoolExecutor(max_workers=2) as pool:
            bg = pool.submit(self.chat, "background LONGREPLY", max_tokens=60)
            self._wait_log(lambda p: p[0] == "GEN", "background generation")
            long_reply = pool.submit(timed, long_q)
            self._wait_log(lambda p: p[0] == "BGEN" and int(p[2]) > 1000 and int(p[3]) > 0, "long admission")
            short_reply = timed(short_q)
            bg.result()
            return {long_q: long_reply.result(), short_q: short_reply}

    def test_an_admission_gives_way_too(self):
        """A long admission gives way to a short request while another slot decodes."""
        self.start(3)
        long_q, short_q = "long " * 600, "short"
        res = self._admission_race(long_q, short_q)
        self.assertEqual(res[long_q][0], "ok, done.")
        self.assertLess(res[short_q][1], res[long_q][1] - 0.5, res)
        log = self.log.read_text().splitlines()
        self.assertTrue(any(x.startswith("YIELD ") for x in log), log)
        self.assertFalse(any(self.engine.slot_busy))

    def test_a_silent_admission_gives_way_without_progress_lines(self):
        """The engine reads a prompt beside the slots' windows and sends no progress line: a short request that
        arrives meanwhile still gets the engine at the next chunk boundary, and the long read finishes after it."""
        self.start(3, nopp=True)
        long_q, short_q = "long " * 600, "short"
        res = self._admission_race(long_q, short_q)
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

    def test_wrap_up_passes_return_to_the_slot_their_last_pass_ended_in(self):
        """Four short conversations fill four slots; each one's next pass keeps only part of what its slot holds (the
        last pass ran on past it), so no slot looks like a continuation, yet every pass goes back to its own slot."""
        self.start(4, slot_cache=True, continuous=True, share_head=True)
        cancel = threading.Event()
        stamps = [{} for _ in range(4)]
        prompts = [list(bytes([65 + i]) * 100) for i in range(4)]          # far under SHARED_HEAD_MIN
        outs = []
        for i in range(4):
            outs.append([t for t in self.engine.generate_batched(prompts[i], 64, {}, cancel, stamps=stamps[i]) if t is not None])
            self.assertIn("last_slot", stamps[i])
        first = [s["last_slot"][0] for s in stamps]
        self.assertEqual(sorted(first), [0, 1, 2, 3], first)
        for i in (3, 0, 2, 1):                                               # the wrap-up passes arrive out of order
            for _ in self.engine.generate_batched(prompts[i] + outs[i][:5] + list(b" wrap"), 16, {}, cancel, stamps=stamps[i]):
                pass
            self.assertIn("last_slot", stamps[i])
            self.assertEqual(stamps[i]["last_slot"][0], first[i], (i, first))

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
            meet, _ = self.engine._meet(handle, self.engine.gen)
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
                match, _ = e._meet(handle, e.gen)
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

    def test_bdone_carries_the_ssd_lookups(self):
        e = ProcessEngine("missing-executable", [], lazy=True)
        e.batch = 2
        e._parse_done("DONE 1 10 1.0 2.0 length 0 0 0 0 0 0 5 0.0 10 0 1")
        self.assertEqual(e.last["file_reads"], 5)
        e._bdone_last("BDONE 0 30 stop 9.0 20 40 6 100 200 10 37".split())          # the slot's own lookups
        self.assertEqual((e.last["lookups"], e.last["offloaded"], e.last["file_reads"]), (200, 10, 37))
        e._bdone_last("BDONE 0 30 stop 9.0 20 40 6 100 200 10".split())             # an older engine: none, never the admission's
        self.assertNotIn("file_reads", e.last)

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

    def test_raw_completions_honor_opencode_session_pinning(self):
        self.start(3)

        def complete(prompt):
            req = urllib.request.Request(self.base + "/v1/completions",
                                         data=json.dumps({"prompt": prompt, "max_tokens": 64}).encode(),
                                         headers={"Content-Type": "application/json", "x-session-id": "parent",
                                                  "x-opencode-session-id": "worker", "x-session-conversations": "1"})
            with urllib.request.urlopen(req, timeout=30) as response:
                return json.load(response)
        self.together([lambda: complete("alpha " * 10), lambda: complete("beta " * 14)])
        self.assertEqual(len(self.slots_of("worker")), 1)
        self.assertFalse(self.slots_of("parent"))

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
        from serve.service_core import done_line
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

    def test_slot_drafts_snapshots_are_thread_safe(self):
        """Concurrent _note_bdone writers and get_slot_drafts readers: no torn snapshot, no lost update."""
        e = ProcessEngine("missing-executable", [], lazy=True)
        writers, rounds = 4, 300
        errors, seen = [], {"snapshots": 0, "nonempty": 0}
        gate = threading.Barrier(writers + 1)  # the reader starts only once every writer landed its first round
        stop = threading.Event()

        def write(slot: int):
            try:
                for n in range(1, rounds + 1):
                    e._note_bdone(slot, ["BDONE", str(slot), "9", "stop", "1.0", str(n), str(3 * n)])
                    if n == 1:
                        gate.wait(10)
            except BaseException as exc:
                errors.append(exc)

        def read():
            try:
                gate.wait(10)
                while not stop.is_set():
                    snap = e.get_slot_drafts()
                    if not isinstance(snap, dict) or any(
                        not isinstance(v, tuple) or len(v) != 3 for v in snap.values()
                    ):
                        errors.append(AssertionError(f"torn snapshot: {snap!r}"))
                        return
                    seen["snapshots"] += 1
                    seen["nonempty"] += bool(snap)
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=write, args=(s,)) for s in range(writers)]
        reader = threading.Thread(target=read)
        for t in threads + [reader]:
            t.start()
        for t in threads:
            t.join(10)
            self.assertFalse(t.is_alive())
        stop.set()
        reader.join(10)
        self.assertFalse(reader.is_alive())
        self.assertEqual(errors, [])
        drafts = e.get_slot_drafts()
        self.assertEqual(set(drafts), set(range(writers)))  # no lost update: every slot survived
        for s in range(writers):
            self.assertEqual(drafts[s][0], rounds)          # the slot's last write wins
            self.assertEqual(drafts[s][1], 3 * rounds)
        self.assertGreater(seen["nonempty"], 0)

    def test_slot_drafts_lazy_fallback_without_lock(self):
        """A ProcessEngine built via __new__ (no __init__, no drafts lock): writes and snapshots work unlocked."""
        e = ProcessEngine.__new__(ProcessEngine)
        e.slot_drafts = {}                                  # an instance dict: the class default stays untouched
        self.assertNotIn("_slot_drafts_lock", e.__dict__)
        writers, rounds = 4, 200
        errors, stop = [], threading.Event()

        def write(slot: int):
            try:
                for n in range(1, rounds + 1):
                    e._note_bdone(slot, ["BDONE", str(slot), "9", "stop", "1.0", str(n), str(3 * n)])
            except BaseException as exc:
                errors.append(exc)

        def read():
            try:
                while not stop.is_set():
                    e.get_slot_drafts()
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=write, args=(s,)) for s in range(writers)]
        reader = threading.Thread(target=read)
        for t in threads + [reader]:
            t.start()
        for t in threads:
            t.join(10)
            self.assertFalse(t.is_alive())
        stop.set()
        reader.join(10)
        self.assertFalse(reader.is_alive())
        self.assertEqual(errors, [])                        # the lazy getattr fallback covers the write and the read path
        drafts = e.get_slot_drafts()
        self.assertEqual(set(drafts), set(range(writers)))
        for s in range(writers):
            self.assertEqual(drafts[s][0], rounds)
        self.assertEqual(ProcessEngine.slot_drafts, {})


class SlotHint(unittest.TestCase):
    """Where a request's next pass goes: the slot its last pass ended in (`pick_slot`'s `prefer`, `slot_hint`)."""
    engine = test_parallel.PickSlot.engine

    def test_a_wrap_up_pass_returns_to_the_slot_its_last_pass_ended_in(self):
        # Four conversations idle in four slots, each holding 117 tokens; the next pass of each keeps only 98 of them
        # (the last pass ran on past what the next prompt keeps), so no slot looks like a continuation of its prompt.
        def run(hinted):
            e = self.engine(4)
            e.gen = 1
            e.slot_held = [117] * 4
            e.slot_used = [1.0, 2.0, 3.0, 4.0]
            stamps = [{} for _ in range(4)]
            for i in range(4):
                e.stamp_slot(stamps[i], i)
            where = {i: i for i in range(4)}            # the slot each conversation's cache sits in
            now, misses = 10.0, 0
            for i in (3, 0, 2, 1):                      # the order the wrap-up passes arrive in
                meet = [98 if where.get(i) == b else 0 for b in range(4)]
                slot = e.pick_slot(meet, 110, prefer=e.slot_hint(stamps[i]) if hinted else None)
                if where.get(i) != slot:                # read again from the start, over whatever the slot held
                    misses += 1
                    for j in [j for j, b in where.items() if b == slot]:
                        del where[j]
                    where[i] = slot
                now += 1.0
                e._hold(slot, 110)
                e.slot_used[slot] = now
            return misses
        self.assertGreaterEqual(run(False), 2)          # each miss wipes a conversation whose pass has not come yet
        self.assertEqual(run(True), 0)

    def test_the_preferred_slot_only_where_it_is_the_requests_to_take(self):
        e = self.engine(3)
        e.slot_held = [100, 100, 100]
        e.slot_used = [0.0, 5.0, 9.0]
        meet = [0, 0, 90]                               # slot 2 keeps 90 of its 100 tokens: not a continuation
        self.assertEqual(e.pick_slot(meet, 110), 0)     # without the hint the least recently used slot goes
        self.assertEqual(e.pick_slot(meet, 110, prefer=2), 2)
        self.assertEqual(e.pick_slot([0, 0, 0], 110, prefer=2), 0)          # it covers nothing of the prompt
        self.assertEqual(e.pick_slot(meet, 110, prefer=None), 0)
        e.slot_busy[2] = True
        self.assertEqual(e.pick_slot(meet, 110, prefer=2), 0)               # busy: never waited for
        e.slot_busy[2] = False
        # ownership: the session's own or an unowned slot; another session's is not taken, even with no session
        self.assertEqual(e.pick_slot(meet, 110, "s", prefer=2), 2)
        e.claim_slot(2, "s")
        self.assertEqual(e.pick_slot(meet, 110, "s", prefer=2), 2)
        self.assertEqual(e.pick_slot(meet, 110, "t", prefer=2), 0)
        self.assertEqual(e.pick_slot(meet, 110, None, prefer=2), 0)
        e.slot_owner.clear()
        self.assertEqual(e.pick_slot(meet, 110, None, prefer=2), 2)

    def test_the_preferred_slot_does_not_outrank_a_better_prefix(self):
        e = self.engine(3)
        e.slot_held = [100, 117, 100]
        e.slot_used = [5.0, 0.0, 9.0]
        # slot 0's conversation is continued whole (100 of 100 kept); slot 1 is the hint, keeping 98 of its 117
        self.assertEqual(e.pick_slot([100, 98, 0], 150, prefer=1), 0)
        # a long start shared with another slot ranks above the hint too
        e.slot_held = [4000, 117, 0]
        self.assertEqual(e.pick_slot([1500, 98, 0], 1600, prefer=1), 0)
        # the session's own slot with the hint wins over an unowned slot that holds nothing of the prompt
        e.slot_held = [0, 117, 0]
        e.claim_slot(1, "s")
        self.assertEqual(e.pick_slot([0, 98, 0], 110, "s", prefer=1), 1)

    def test_a_short_match_on_the_preferred_own_slot_does_not_outrank_an_unowned_start(self):
        e = self.engine(3)
        e.slot_held = [100, 100, 100]
        e.slot_used = [0.0, 1.0, 2.0]
        e.claim_slot(0, "s")
        meet = [1, 100, 0]                              # the hint matches one token; unowned slot 1 is continued whole
        self.assertEqual(e.pick_slot(meet, 150, "s"), 1)
        self.assertEqual(e.pick_slot(meet, 150, "s", prefer=0), 1)
        e.slot_held = [100, 4000, 100]                  # a long start shared with an unowned slot ranks above it too
        self.assertEqual(e.pick_slot([1, 1500, 0], 1600, "s", prefer=0), 1)
        e.slot_held = [117, 117, 100]
        self.assertEqual(e.pick_slot([98, 98, 0], 110, "s", prefer=0), 0)   # a tie goes to the hint
        self.assertEqual(e.pick_slot([1, 0, 0], 150, "s", prefer=0), 0)     # no unowned slot holds a start: it stands in
        self.assertEqual(e.pick_slot([0, 0, 0], 150, "s", prefer=0), 1)     # it covers nothing: the least recently used
        e.slot_held = [100, 100, 100]
        self.assertEqual(e.pick_slot([100, 0, 0], 150, "s", prefer=0), 0)   # continued whole: no hint needed

    def test_a_pinned_session_keeps_its_own_slot_whatever_the_hint(self):
        e = self.engine(3)
        e.slot_held = [100, 100, 100]
        e.slot_used = [0.0, 5.0, 9.0]
        e.claim_slot(0, "s")
        self.assertEqual(e.pick_slot([0, 0, 90], 110, "s", pin_session=True, prefer=2), 0)
        e.slot_busy[0] = True                           # its own slot is busy: waits, whatever the hint
        self.assertIsNone(e.pick_slot([0, 0, 90], 110, "s", pin_session=True, prefer=2))

    def test_a_slot_hint_ends_when_the_slot_is_used_or_the_engine_restarts(self):
        e = self.engine(2)
        e.gen = 1
        stamps = {}
        e.stamp_slot(stamps, 1)
        self.assertEqual(stamps, {"last_slot": (1, 1, 0)})
        self.assertEqual(e.slot_hint(stamps), 1)
        self.assertIsNone(e.slot_hint({}))
        self.assertIsNone(e.slot_hint(None))
        e._hold(1, 5)                               # another request held the slot since
        self.assertIsNone(e.slot_hint(stamps))
        e.stamp_slot(stamps, 1)
        e.slot_busy[1] = True
        self.assertIsNone(e.slot_hint(stamps))
        e.slot_busy[1] = False
        self.assertEqual(e.slot_hint(stamps), 1)
        e.gen = 2                                   # the engine restarted
        self.assertIsNone(e.slot_hint(stamps))
        e.gen = 1
        e.slot_epoch, e.slot_busy = [0], [False]    # and came back with fewer slots: the stamp's index is out of range
        self.assertIsNone(e.slot_hint(stamps))

    def test_a_slot_hint_is_the_requests_own(self):
        e = self.engine(3)
        e.gen = 1
        first, second = {}, {}
        e.stamp_slot(first, 1)
        e.stamp_slot(None, 0)                       # an engine call without stamps records nothing
        self.assertEqual(e.slot_hint(first), 1)
        self.assertIsNone(e.slot_hint(second))      # an unrelated request has no hint
        self.assertEqual(second, {})
        e.slot_held = [100, 100, 100]
        e.slot_used = [9.0, 5.0, 0.0]
        meet = [0, 90, 0]                           # the unrelated prompt shares 90 tokens with slot 1's conversation
        self.assertEqual(e.pick_slot(meet, 110, prefer=e.slot_hint(second)), 2)   # still the least recently used
        self.assertEqual(e.pick_slot(meet, 110, prefer=e.slot_hint(first)), 1)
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
