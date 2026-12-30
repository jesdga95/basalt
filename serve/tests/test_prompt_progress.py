"""llama.cpp's `prompt_progress` on streamed chat completions and `/v1/responses`, opt-in with `return_progress: true`."""
from __future__ import annotations

import json
import os
import queue
import re
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from serve.engine.errors import EngineDied  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.process import ProcessEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.tests.test_resume_effective_cap import _bare_process_engine  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CTX = 4096


class ReadingEngine(MockEngine):
    """The mock engine that reads each prompt in STEP-token chunks, a heartbeat after each, as ProcessEngine does with
    its PP lines; the figures are per thread, so a batch's requests keep their own."""
    STEP = 10
    CACHE = 4

    def __init__(self, *a, cache=CACHE, lines=True, **kw):
        super().__init__(*a, **kw)
        self.cache, self.lines, self.tl = cache, lines, threading.local()

    def prompt_progress(self):
        return dict(getattr(self.tl, "state", None) or {})

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        n = len(ids)
        self.tl.state = {"cache": self.cache}
        if self.lines:
            at = self.cache
            while at < n:
                at = min(n, at + self.STEP)
                self.tl.state = {"cache": self.cache, "read": at, "total": n, "ms": 5.0 * at}
                yield None
        yield from super().generate(ids, max_new, sampling, cancel, embeddings, session)


def sse(raw: bytes) -> list:
    return [json.loads(line[6:]) for line in raw.decode().splitlines() if line.startswith("data: {")]


class Served(unittest.TestCase):
    engine_args: dict = {}

    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine = ReadingEngine(tok, "</think>\n\nok", max_context=CTX, **cls.engine_args)
        cls.svc = Service(cls.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def post(self, body):
        body = {"model": "basalt", "max_tokens": 20, "stream": True,
                "messages": [{"role": "user", "content": "hello " * 12}], **body}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read()

    def post_responses(self, body):
        body = {"model": "basalt", "max_output_tokens": 20, "stream": True,
                "input": "hello " * 12, **body}
        req = urllib.request.Request(self.base + "/v1/responses", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read()


class PromptProgress(Served):
    def test_flag_on_sends_progress_chunks_then_the_answer(self):
        chunks = sse(self.post({"return_progress": True}))
        prog = [c for c in chunks if "prompt_progress" in c]
        self.assertGreaterEqual(len(prog), 2)
        total = self.engine.last_prompt.__len__()
        for c in prog:
            self.assertEqual(c["object"], "chat.completion.chunk")
            self.assertEqual(len(c["choices"]), 1)                      # a normal chunk, not an empty `choices`
            self.assertEqual(c["choices"][0]["delta"], {"role": "assistant", "content": None})
            self.assertEqual(set(c["prompt_progress"]), {"total", "cache", "processed", "time_ms"})
            self.assertEqual(c["prompt_progress"]["total"], total)
            self.assertEqual(c["prompt_progress"]["cache"], ReadingEngine.CACHE)
        processed = [c["prompt_progress"]["processed"] for c in prog]
        self.assertEqual(processed, sorted(set(processed)))             # grows, never repeats
        self.assertEqual(processed[0], ReadingEngine.CACHE + ReadingEngine.STEP)   # the cache counts as processed
        self.assertEqual(processed[-1], total)                          # the last one is the whole prompt
        self.assertEqual(prog[-1]["prompt_progress"]["time_ms"], 5 * total)
        first_text = next(i for i, c in enumerate(chunks) if c["choices"][0]["delta"].get("content"))
        self.assertTrue(all(chunks.index(c) < first_text for c in prog))   # all before the answer
        self.assertEqual("".join(c["choices"][0]["delta"].get("content") or "" for c in chunks), "ok")

    def test_flag_off_is_the_stream_it_always_was(self):
        def shape(raw):
            return re.sub(rb'"(id|created)": ?("[^"]*"|\d+)', rb'"\1":0', raw)
        plain = shape(self.post({}))
        self.assertEqual(shape(self.post({"return_progress": False})), plain)
        self.assertNotIn(b"prompt_progress", plain)

    def test_an_engine_without_figures_sends_none(self):
        class Quiet(MockEngine):
            pass
        tok = ByteTokenizer()
        svc = Service(Quiet(tok, "ok", max_context=CTX), tok,
                      ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions",
                                         data=json.dumps({"model": "basalt", "stream": True, "max_tokens": 5,
                                                          "return_progress": True,
                                                          "messages": [{"role": "user", "content": "hi"}]}).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                self.assertNotIn(b"prompt_progress", r.read())
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_not_streamed_has_no_progress(self):
        raw = self.post({"return_progress": True, "stream": False})
        self.assertNotIn(b"prompt_progress", raw)

    def test_a_non_boolean_is_a_400(self):
        for bad in ("yes", 1, [True]):
            with self.assertRaises(urllib.error.HTTPError) as cm:
                self.post({"return_progress": bad})
            self.assertEqual(cm.exception.code, 400)
            self.assertIn("return_progress", cm.exception.read().decode())

    def test_responses_flag_on_sends_progress_events_then_the_answer(self):
        events = sse(self.post_responses({"return_progress": True}))
        prog = [e for e in events if "prompt_progress" in e]
        self.assertGreaterEqual(len(prog), 2)
        total = len(self.engine.last_prompt)
        self.assertEqual([e["sequence_number"] for e in events], list(range(len(events))))
        for e in prog:
            self.assertEqual(e["type"], "response.in_progress")
            self.assertEqual(e["response"]["status"], "in_progress")
            self.assertEqual(set(e["prompt_progress"]), {"total", "cache", "processed", "time_ms"})
            self.assertEqual(e["prompt_progress"]["total"], total)
            self.assertEqual(e["prompt_progress"]["cache"], ReadingEngine.CACHE)
        processed = [e["prompt_progress"]["processed"] for e in prog]
        self.assertEqual(processed, sorted(set(processed)))
        self.assertEqual(processed[0], ReadingEngine.CACHE + ReadingEngine.STEP)
        self.assertEqual(processed[-1], total)
        self.assertEqual(prog[-1]["prompt_progress"]["time_ms"], 5 * total)
        first_item = next(i for i, e in enumerate(events) if e["type"] == "response.output_item.added")
        self.assertTrue(all(events.index(e) < first_item for e in prog))
        text = "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta")
        self.assertEqual(text, "ok")

    def test_responses_flag_off_is_the_stream_it_always_was(self):
        def shape(raw):
            return re.sub(rb'"(id|item_id|created_at|completed_at)": ?("[^"]*"|\d+)', rb'"\1":0', raw)
        plain = shape(self.post_responses({}))
        self.assertEqual(shape(self.post_responses({"return_progress": False})), plain)
        self.assertNotIn(b"prompt_progress", plain)

    def test_responses_an_engine_without_figures_sends_none(self):
        class Quiet(MockEngine):
            pass
        tok = ByteTokenizer()
        svc = Service(Quiet(tok, "ok", max_context=CTX), tok,
                      ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/v1/responses",
                                         data=json.dumps({"model": "basalt", "stream": True, "max_output_tokens": 5,
                                                          "return_progress": True, "input": "hi"}).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                self.assertNotIn(b"prompt_progress", r.read())
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_responses_not_streamed_has_no_progress(self):
        raw = self.post_responses({"return_progress": True, "stream": False})
        self.assertNotIn(b"prompt_progress", raw)
        body = json.loads(raw)
        self.assertEqual(body["status"], "completed")

    def test_responses_a_non_boolean_is_a_400(self):
        for bad in ("yes", 1, [True]):
            with self.assertRaises(urllib.error.HTTPError) as cm:
                self.post_responses({"return_progress": bad})
            self.assertEqual(cm.exception.code, 400)
            err = json.loads(cm.exception.read())["error"]
            self.assertEqual(err["type"], "invalid_request_error")
            self.assertEqual(err["param"], "return_progress")


class FullyCached(Served):
    engine_args = {"cache": 60, "lines": False}

    def test_a_prompt_read_from_the_cache_ends_with_one_whole_chunk(self):
        prog = [c["prompt_progress"] for c in sse(self.post({"return_progress": True})) if "prompt_progress" in c]
        total = len(self.engine.last_prompt)
        self.assertEqual(prog, [{"total": total, "cache": min(60, total), "processed": total, "time_ms": 0}])

    def test_responses_prompt_read_from_the_cache_ends_with_one_whole_event(self):
        prog = [e["prompt_progress"] for e in sse(self.post_responses({"return_progress": True}))
                if "prompt_progress" in e]
        total = len(self.engine.last_prompt)
        self.assertEqual(prog, [{"total": total, "cache": min(60, total), "processed": total, "time_ms": 0}])


class Parallel(Served):
    engine_args = {"batch": 2}

    def test_each_request_reports_its_own_prompt(self):
        out: dict[int, list] = {}

        def run(i, words):
            raw = self.post({"return_progress": True, "messages": [{"role": "user", "content": "w " * words}]})
            out[i] = [c["prompt_progress"] for c in sse(raw) if "prompt_progress" in c]
        ts = [threading.Thread(target=run, args=(i, w)) for i, w in enumerate((15, 40))]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertEqual(len(out), 2)
        totals = sorted(p[-1]["total"] for p in out.values())
        self.assertLess(totals[0], totals[1])
        for p in out.values():
            self.assertEqual({q["total"] for q in p}, {p[-1]["total"]})
            self.assertEqual(p[-1]["processed"], p[-1]["total"])

    def test_responses_each_request_reports_its_own_prompt(self):
        out: dict[int, list] = {}

        def run(i, words):
            raw = self.post_responses({"return_progress": True, "input": "w " * words})
            out[i] = [e["prompt_progress"] for e in sse(raw) if "prompt_progress" in e]
        ts = [threading.Thread(target=run, args=(i, w)) for i, w in enumerate((15, 40))]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertEqual(len(out), 2)
        totals = sorted(p[-1]["total"] for p in out.values())
        self.assertLess(totals[0], totals[1])
        for p in out.values():
            self.assertEqual({q["total"] for q in p}, {p[-1]["total"]})
            self.assertEqual(p[-1]["processed"], p[-1]["total"])


class EngineLines(unittest.TestCase):
    """ProcessEngine keeps the read of the request each thread runs, from its RESUME and PP/PL lines."""

    def engine(self, lines):
        eng = object.__new__(ProcessEngine)
        eng.lines = queue.Queue()
        for line in lines:
            eng.lines.put(line)
        eng._send = lambda text: None
        eng._ctl_mode, eng._ctl_result = "solo", None
        eng.progress = eng.prefill_tok_s_mean = None
        eng._last_done = None
        eng._parse_done = lambda line: None
        return eng

    def test_resume_and_pp_lines(self):
        eng = self.engine(["RESUME 30", "PP 40 100 12 50.0", "PL 70 100 30 50.0", "PP 100 100 40 50.0", "DONE 0"])
        seen = []
        for x in eng._control(threading.Event(), lambda t: None):
            seen.append(eng.prompt_progress())
        self.assertEqual(seen, [{"cache": 30, "read": 40, "total": 100, "ms": 12.0},
                                {"cache": 30, "read": 70, "total": 100, "ms": 30.0},
                                {"cache": 30, "read": 100, "total": 100, "ms": 40.0}])
        eng._reset_read()
        self.assertEqual(eng.prompt_progress(), {})

    def test_batched_read_replaces_shared_progress_only_when_it_starts(self):
        for continuous, command in ((False, "GEN"), (True, "BGEN")):
            with self.subTest(command=command):
                eng = _bare_process_engine(batch=2)
                eng.info["continuous"] = continuous
                eng._note_live("PL 1 4 10 100.0")
                seen = []

                def hold(ids, embeddings, expected_gen=None):
                    self.assertEqual(expected_gen, eng.gen)
                    seen.append(("hold", eng.progress, eng.prefill_tok_s_mean))
                    eng._note_live("PL 2 4 20 100.0")  # the previous reader advances before admission
                    return 1, len(ids), eng.gen

                def send(cmd, target=None):
                    if cmd.startswith("PMATCH "):
                        eng.lines.put("PMATCH 1 0:0 0:0")
                    elif cmd.startswith(command + " "):
                        seen.append((command, eng.progress, eng.prefill_tok_s_mean))
                        eng.lines.put("PL 2 3 10 200.0")
                        if continuous:
                            eng.lines.put("BADM 0 1")
                            eng.slot_q[0].put("BT 0 65")
                            eng.slot_q[0].put("BDONE 0 1 length 1.0 0 0 1")
                        else:
                            eng.lines.put("T 65")
                            eng.lines.put("DONE 1 3 1.0 1.0 length 0 0 0")

                eng._hold_prompt, eng._send = hold, send
                gen = eng.generate_batched([1, 2, 3], 2, {}, threading.Event())
                self.assertIsNone(next(gen))
                self.assertEqual(seen, [("hold", (1, 4), 100.0), (command, None, None)])
                self.assertEqual((eng.progress, eng.prefill_tok_s_mean), ((2, 3), 200.0))
                self.assertEqual(next(gen), 65)
                decoding = eng.progress, eng.prefill_tok_s_mean
                self.assertEqual(list(gen), [])
                self.assertEqual(decoding, (None, None))
                self.assertEqual((eng.progress, eng.prefill_tok_s_mean), (None, None))
                self.assertEqual(eng.prompt_progress()["read"], 2)

    def test_completed_reader_is_not_reported_during_next_prompt_hold(self):
        eng = _bare_process_engine(batch=2, max_context=8192)
        eng.info["continuous"] = True
        svc = Service(eng, ByteTokenizer(), ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        held = []

        def hold(ids, embeddings, expected_gen=None):
            self.assertEqual(expected_gen, eng.gen)
            row = svc.slot_table()[0][0]
            held.append((row["state"], row["prompt_tokens"], row["prefill_done"], svc._prefill_tok_s_mean()))
            return 1, len(ids), eng.gen

        def send(cmd, target=None):
            if cmd.startswith("PMATCH "):
                eng.lines.put("PMATCH 1 0:0 0:0")
            elif cmd.startswith("BGEN "):
                slot = int(cmd.split()[1])
                eng.lines.put(f"PL {n} {n} 2000 {n / 2}")
                eng.lines.put(f"BADM {slot} 1")
                eng.slot_q[slot].put(f"BT {slot} 65")
                eng.slot_q[slot].put(f"BDONE {slot} 1 length 1.0 0 0 1")

        eng._hold_prompt, eng._send = hold, send
        for n in (6000, 5000):
            svc.live_reqs[1] = ({"busy": True, "first_token": None, "prompt_tokens": n}, [])
            gen = eng.generate_batched([1] * n, 2, {}, threading.Event())
            self.assertIsNone(next(gen))
            self.assertEqual(svc._prefill_tok_s_mean(), n / 2)
            self.assertEqual(list(gen), [65])
            svc.live_reqs.clear()
        self.assertEqual(held, [("prefill", 6000, None, None), ("prefill", 5000, None, None)])

    def test_stale_generation_during_prompt_hold_preserves_progress(self):
        eng = _bare_process_engine(batch=2)
        eng.prompt_q = queue.Queue()
        eng.info["continuous"] = True
        eng._note_live("PL 1 4 10 100.0")
        sent = []
        eng._send = lambda cmd, target=None: sent.append(cmd)
        real_reserve = eng._reserve_prompt

        def reserve_then_restart(cancel):
            permit = yield from real_reserve(cancel)
            eng.gen += 1
            return permit

        eng._reserve_prompt = reserve_then_restart
        seen_expected = []
        real_hold = eng._hold_prompt

        def hold(ids, embeddings, expected_gen=None):
            seen_expected.append(expected_gen)
            return real_hold(ids, embeddings, expected_gen=expected_gen)

        eng._hold_prompt = hold
        gen = eng.generate_batched([1, 2, 3], 2, {}, threading.Event())
        with self.assertRaises(EngineDied) as ctx:
            next(gen)
        self.assertIn("restarted", str(ctx.exception))
        self.assertEqual(seen_expected, [1])
        self.assertEqual(eng.gen, 2)
        self.assertEqual(eng._sent, [])
        self.assertEqual(sent, [])
        self.assertEqual(eng.prompt_permits, {})
        self.assertEqual((eng.progress, eng.prefill_tok_s_mean), ((1, 4), 100.0))

    def test_no_shared_progress_after_read_without_a_token(self):
        for end in ("BWAIT 0", "DONE 0", "BADM 0 2"):
            with self.subTest(end=end):
                eng = self.engine(["PP 40 100 12 50.0", end])
                gen = eng._control(threading.Event(), lambda t: None)
                self.assertIsNone(next(gen))
                self.assertEqual(eng.progress, (40, 100))
                self.assertEqual(list(gen), [])
                self.assertEqual((eng.progress, eng.prefill_tok_s_mean), (None, None))
                self.assertEqual(eng.prompt_progress()["read"], 40)

    def test_a_read_that_gave_way_keeps_its_original_cache_and_elapsed_time(self):
        from serve.api.openai import openai_chunks

        eng = _bare_process_engine(batch=2)
        eng.info["continuous"] = True
        eng._hold_prompt = lambda ids, emb, expected_gen=None: (1, len(ids), eng.gen)
        eng._meet = lambda handle, born: ([0, 0], set())
        svc = Service(eng, ByteTokenizer(), ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        # Twice a shorter prompt gets to go first. The second resume reads from an earlier checkpoint.
        for line in (
            "RESUME 100 800 4", "PP 500 800 100 4000", "YIELDED 0 500",
            "DONE 0 800 120 0 cancel 0 0 100 0 0 0 0 0 400 0 0 100", "BADM 0 0",
            "RESUME 500 800 4", "PL 650 800 35 4300", "YIELDED 0 650",
            "DONE 0 800 50 0 cancel 0 0 500 0 0 0 0 0 150 0 0 35", "BADM 0 0",
            "RESUME 550 800 4", "PP 600 800 15 3300", "PP 800 800 70 3500", "T 65",
            "DONE 1 800 90 1 stop 0 0 550 0 0 0 0 0 250 0 0 70", "BADM 0 0",
        ):
            eng.lines.put(line)
        prefix_reads = []
        eng._prefix_read = lambda held, at: prefix_reads.append(at)
        eng._shorter_waiting = lambda *args: True
        req = {"stream": True, "return_progress": True}
        chunks = list(openai_chunks(svc, req, [84] * 800, False, [], 4, threading.Event(), include_usage=True))
        progress = [c["prompt_progress"] for c in chunks if c and "prompt_progress" in c]
        self.assertEqual([(p["cache"], p["processed"], p["time_ms"]) for p in progress],
                         [(100, 500, 100), (100, 650, 155), (100, 650, 185), (100, 800, 240)])
        self.assertEqual(chunks[-1]["usage"]["prompt_tokens_details"]["cached_tokens"], 100)
        self.assertIn(600, prefix_reads)  # the engine is back at 600 while the stream still shows 650
        self.assertEqual(eng.net_read, (205, 800))  # the 100 re-read tokens still count towards throughput
        eng._start_read()                           # a new request on the same thread starts from scratch
        eng._note_resume("RESUME 20")
        self.assertEqual(eng.prompt_progress(), {"cache": 20})

    def test_another_thread_does_not_see_it(self):
        eng = self.engine(["PP 40 100 12 50.0", "DONE 0"])
        for _ in eng._control(threading.Event(), lambda t: None):
            pass
        other = []
        t = threading.Thread(target=lambda: other.append(eng.prompt_progress()))
        t.start()
        t.join()
        self.assertEqual(other, [{}])
        self.assertEqual(eng.prompt_progress()["read"], 40)


class SlotReusedDuringPrefill(unittest.TestCase):
    """/slots publishes each request's RESUME prefix count on PP/PL before the first token."""

    def test_solo_and_raw_publish_reused_before_first_token(self):
        tok = ByteTokenizer()
        template = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")
        for raw in (False, True):
            with self.subTest(raw=raw):
                seen = []

                class PeekEngine(MockEngine):
                    def __init__(self):
                        super().__init__(tok, "Hi.")
                        self._tl = threading.local()

                    def prompt_progress(self):
                        return dict(getattr(self._tl, "state", None) or {})

                    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
                        self._tl.state = {"cache": 3, "read": 4, "total": len(ids), "ms": 10.0}
                        yield None
                        seen.append(svc.slot_table()[0][0])
                        # A later RESUME on the same request keeps the first run's reuse count.
                        self._tl.state = {"cache": 5, "read": 5, "total": len(ids), "ms": 12.0}
                        yield None
                        seen.append(svc.slot_table()[0][0])
                        yield from super().generate(ids, max_new, sampling, cancel, embeddings, session)

                svc = Service(PeekEngine(), tok, template)
                prompt = tok.encode("hello world")
                gen = svc.run_raw(prompt, 8, {}, threading.Event()) if raw else svc.run(
                    prompt, False, None, 8, {}, threading.Event()
                )
                for _ in gen:
                    pass
                self.assertEqual((seen[0]["state"], seen[0]["reused"]), ("prefill", 3))
                self.assertEqual((seen[1]["state"], seen[1]["reused"]), ("prefill", 3))

    def test_concurrent_slots_keep_reused_isolated(self):
        tok = ByteTokenizer()
        eng = MockEngine(tok, "Hi.")
        eng.batch = 2
        eng._tl = threading.local()
        eng.prompt_progress = lambda: dict(getattr(eng._tl, "state", None) or {})
        svc = Service(eng, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        st0 = {"busy": True, "first_token": None, "started": 1.0, "prompt_tokens": 200, "generated": 0,
               "reused": None, "slot": 0, "thread": 10}
        st1 = {"busy": True, "first_token": None, "started": 1.0, "prompt_tokens": 100, "generated": 0,
               "reused": None, "slot": 1, "thread": 20}
        svc.live_reqs = {1: (st0, []), 2: (st1, [])}

        def read(st, cache):
            eng._tl.state = {"cache": cache}
            svc._note_read_reused(st)

        t0 = threading.Thread(target=read, args=(st0, 120))
        t1 = threading.Thread(target=read, args=(st1, 25))
        t0.start()
        t1.start()
        t0.join()
        t1.join()
        rows, _ = svc.slot_table()
        self.assertEqual((rows[0]["reused"], rows[1]["reused"]), (120, 25))

    def test_invalid_clamped_and_post_first_token_cases(self):
        tok = ByteTokenizer()
        eng = MockEngine(tok, "Hi.")
        eng._tl = threading.local()
        eng.prompt_progress = lambda: dict(getattr(eng._tl, "state", None) or {})
        svc = Service(eng, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        st = {"prompt_tokens": 100, "reused": None, "first_token": None}
        for bad in (None, True, False, -1, "5"):
            eng._tl.state = {"cache": bad}
            svc._note_read_reused(st)
            self.assertIsNone(st["reused"])
        eng._tl.state = {"cache": 150}
        svc._note_read_reused(st)
        self.assertEqual(st["reused"], 100)
        st_decoding = {"prompt_tokens": 100, "reused": None, "first_token": 1.0}
        eng._tl.state = {"cache": 40}
        svc._note_read_reused(st_decoding)
        self.assertIsNone(st_decoding["reused"])


if __name__ == "__main__":
    unittest.main()
