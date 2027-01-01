"""Live rate, the own page and web app, usage and status, timings and drafts."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))   # the real tokenizer
from serve.frontend import ChatTemplate  # noqa: E402
from serve.engine.errors import EngineDied  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.process import ProcessEngine  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.service_core import request_timings  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from serve.tests.test_server import CTX, ROOT, RecordingEngine  # noqa: E402


class LiveRate(unittest.TestCase):
    """live.tok_s is a windowed rate, and a request without a DONE keeps no counters."""

    PACE_S = 0.02                    # 50 tokens/s: a 30-token answer takes about 0.6 s
    TOKENS = 30

    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, "x" * self.TOKENS, max_context=CTX, delay_s=self.PACE_S)
        self.svc = Service(self.engine, self.tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def metrics(self):
        with urllib.request.urlopen(self.base + "/metrics", timeout=10) as r:
            return json.loads(r.read())

    def test_the_reading_line_shows_the_average_speed(self):
        from types import SimpleNamespace
        st = {"started": time.time() - 10, "first_token": None, "prompt_tokens": 3905}
        for eng, want in ((SimpleNamespace(progress=(2048, 3905), prefill_tok_s_mean=410.2),
                           "[server] s1 read  pp=2048/3905 410t/s 10s"),
                          (SimpleNamespace(progress=(2048, 3905), prefill_tok_s_mean=None),
                           "[server] s1 read  pp=2048/3905 10s"),
                          (SimpleNamespace(progress=None, prefill_tok_s_mean=410.2),
                           "[server] s1 read  pp=3905 10s")):
            self.svc.engine = eng
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.svc._progress(0, st=st)
            self.assertIn(want, out.getvalue())

    def test_waiting_slot_does_not_print_the_readers_progress(self):
        eng = self.svc.engine = ProcessEngine.__new__(ProcessEngine)
        eng.batch = 2
        eng._start_read()
        eng._note_live("PL 1600 3838 3900 410.3")
        st = {"started": time.time() - 10, "first_token": None, "prompt_tokens": 3838}
        with contextlib.redirect_stdout(io.StringIO()) as out:
            waiter = threading.Thread(target=self.svc._progress, args=(0,), kwargs={"st": dict(st, slot=1)})
            waiter.start()
            waiter.join()
            self.svc._progress(0, st=dict(st, slot=0))
        waiting, reading = out.getvalue().splitlines()
        self.assertIn("s2 read  pp=3838 ", waiting)
        self.assertNotIn("t/s", waiting)
        self.assertIn("s1 read  pp=1600/3838 410t/s ", reading)

    def test_done_line_formats(self):
        from serve.service_core import done_line, request_timings
        last = {"prompt_ms": 1200.0, "decode_ms": 8560.0, "generated": 412, "reused": 3700,
                "drafts_offered": 100, "drafts_accepted": 65}
        tm = request_timings(3838, 412, last)
        # 138 newly read tokens: the time, no rate; drafts give acc and dl
        self.assertEqual(done_line(0, 3838, 412, "stop", False, tm, 1.3, 40.0, 2.9, 0.897, 0.393),
                         "[server] s1 done  pp=3838/3700c 1.2s  tg=412 48.1t/s acc=65% dl=2.9  ttft=1.3s  "
                         "end=stop  hit=89.7%  pcie=39.3%")
        # 512 or more newly read tokens: the read rate, and no cache
        tm = request_timings(2000, 5, {"prompt_ms": 4000.0, "decode_ms": 500.0, "generated": 5})
        self.assertEqual(done_line(2, 2000, 5, "length", False, tm, 4.1, 9.0),
                         "[server] s3 done  pp=2000/0c 4.0s 500t/s  tg=5 10.0t/s  ttft=4.1s  end=length")
        tm = request_timings(512, 5, {"prompt_ms": 1000.0, "decode_ms": 500.0, "generated": 5})
        self.assertIn(" 1.0s 512t/s", done_line(0, 512, 5, "stop", False, tm, 1.0, 9.0))
        tm = request_timings(511, 5, {"prompt_ms": 1000.0, "decode_ms": 500.0, "generated": 5})
        self.assertIn("pp=511/0c 1.0s  ", done_line(0, 511, 5, "stop", False, tm, 1.0, 9.0))
        # no drafting: no acc, no dl; a cancel
        tm = request_timings(3839, 10, {"prompt_ms": 30.0, "decode_ms": 200.0, "generated": 10, "reused": 3838})
        self.assertEqual(done_line(0, 3839, 10, "cancel", True, tm, 0.2, 50.0, 3.0),
                         "[server] s1 done  pp=3839/3838c 0.0s  tg=10 50.0t/s  ttft=0.2s  end=cancelled")
        # no engine clock: the wall rate from 16 tokens, no prompt timing
        self.assertEqual(done_line(0, 100, 0, "stop", False, None, None, 0.0),
                         "[server] s1 done  pp=100/0c  tg=0  end=stop")
        self.assertEqual(done_line(None, 100, 7, "error", False, None, 0.5, 21.0),
                         "[server] s? done  input=100  pp=?/?c  tg=7  ttft=0.5s  end=error")
        self.assertEqual(done_line(0, 80203, 0, "error", False, None, None, 0.0),
                         "[server] s1 done  input=80203  pp=?/?c  tg=0  end=error")
        self.assertIn("pp=3839/3838c", done_line(0, 3839, 10, "error", False, tm, None, 0.0))
        self.assertIn("tg=20 21.0t/s", done_line(0, 100, 20, "stop", False, None, 0.5, 21.0))

    def live(self, rows, now):
        """The live line for requests given as (slot, generated, max, started-ago, windows, window tokens)."""
        from types import SimpleNamespace
        self.svc.engine = SimpleNamespace(batch=4)
        self.svc.live_reqs = {}
        for i, (slot, n, mx, ago, w, wt) in enumerate(rows):
            st = {"busy": True, "slot": slot, "generated": n, "max_tokens": mx, "started": now - ago - 1,
                  "first_token": now - ago, "windows": w, "window_tokens": wt}
            self.svc.live_reqs[i] = (st, [])
        return self.svc.live_line(now)

    def test_live_line_lists_every_generating_slot(self):
        now = time.time()
        self.assertEqual(self.live([(0, 454, 2048, 4.0, 150, 454)], now),
                         "[server] live | s1 tg=454/2048 113.5t/s | total 114t/s")
        line = self.live([(0, 400, 2048, 4.0, 100, 400), (1, 300, 1024, 3.0, 0, 0), (2, 100, 512, 2.0, 50, 100),
                          (3, 0, 512, 1.0, 0, 0)], now)
        self.assertEqual(line, "[server] live | s1 tg=400/2048 100.0t/s | s2 tg=300/1024 100.0t/s | "
                               "s3 tg=100/512 50.0t/s | s4 tg=0/512 0.0t/s | total 250t/s")
        self.assertIsNone(self.live([], now))
        # just after the first token: no rate
        self.assertEqual(self.live([(0, 1, 100, 0.1, 1, 1)], now), "[server] live | s1 tg=1/100 | total --")
        self.assertEqual(self.live([(0, 10, 100, 2.0, 1, 1), (1, 1, 100, 0.1, 1, 1)], now),
                         "[server] live | s1 tg=10/100 5.0t/s | s2 tg=1/100 | total --")
        self.assertEqual(self.live([(0, 0, 100, 2.0, 0, 0)], now),
                         "[server] live | s1 tg=0/100 0.0t/s | total 0t/s")
        self.assertNotIn("acc=", self.live([(0, 454, 2048, 4.0, 150, 454)], now))      # exact figures only on the done line

    def test_live_line_uses_the_last_two_seconds_not_the_mean_since_the_first_token(self):
        from types import SimpleNamespace
        now = time.time()
        rate, n = [], 0
        for i in range(2400):
            n += 1
            rate.append((now - 10 + i / 300, n))
        for i in range(300):
            n += 1
            rate.append((now - 2 + (i + 1) / 150, n))
        self.svc.engine = SimpleNamespace(batch=4)
        self.svc.live_reqs = {0: ({"busy": True, "slot": 0, "generated": n, "max_tokens": 4096,
                                   "started": now - 11, "first_token": now - 10}, rate)}
        line = self.svc.live_line(now)
        self.assertIn(" 150.0t/s", line)   # the last 2 s, not the 270 mean since the first token
        self.assertIn("| total 150t/s", line)

    def test_window_stats_reuses_thread_storage(self):
        from unittest.mock import patch
        eng = ProcessEngine.__new__(ProcessEngine)
        eng._reset_windows()
        with patch("serve.engine.process.threading") as threads:
            eng._count_window(3)
            self.assertEqual(eng.window_stats(), (1, 3))
            threads.local.assert_not_called()

    def test_concurrent_first_windows_keep_both_counts(self):
        from concurrent.futures import ThreadPoolExecutor
        from unittest.mock import patch
        eng = ProcessEngine.__new__(ProcessEngine)
        both = threading.Barrier(2, timeout=10)

        def local():
            both.wait()  # both threads reached the first lookup before either stored a value
            return threading.local()

        def count(tokens):
            eng._count_window(tokens)
            both.wait()
            return eng.window_stats()

        with patch("serve.engine.process.threading", SimpleNamespace(local=local)), ThreadPoolExecutor(2) as pool:
            self.assertEqual(list(pool.map(count, (3, 5))), [(1, 3), (1, 5)])

    def test_the_engine_counts_windows_per_thread(self):
        eng = ProcessEngine.__new__(ProcessEngine)
        eng._reset_windows()
        eng._count_window(3)
        eng._count_window(2)
        seen = []
        t = threading.Thread(target=lambda: seen.append(eng.window_stats()))
        t.start()
        t.join()
        self.assertEqual((eng.window_stats(), seen), ((2, 5), [(0, 0)]))

    def test_a_request_still_reading_has_no_live_entry(self):
        now = time.time()
        self.live([(0, 400, 2048, 4.0, 0, 0)], now)
        self.svc.live_reqs[9] = ({"busy": True, "slot": 1, "generated": 0, "max_tokens": 9, "started": now - 3,
                                 "first_token": None}, [])
        self.assertNotIn("s2", self.svc.live_line(now))

    def test_the_live_line_prints_at_most_every_two_seconds(self):
        now = time.time()
        self.live([(0, 10, 100, 1.0, 0, 0)], now)
        st = self.svc.live_reqs[0][0]
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.svc._progress(0, st=st)
            self.svc._progress(0, st=st)
            self.svc.live_at -= 2.1
            self.svc._progress(0, st=st)
        self.assertEqual(out.getvalue().count("[server] live |"), 2)

    def test_live_progress_lines(self):
        from types import SimpleNamespace
        eng = ProcessEngine.__new__(ProcessEngine)
        eng.progress, eng.prefill_tok_s_mean = None, None
        eng._note_live("PL 1600 3838 3900 410.3")
        self.assertEqual((eng.progress, eng.prefill_tok_s_mean), ((1600, 3838), 410.3))
        eng._note_live("PL garbage")
        self.assertEqual(eng.progress, (1600, 3838))
        st = {"started": time.time() - 6, "first_token": None, "prompt_tokens": 3838}
        self.svc.engine = SimpleNamespace(progress=eng.progress, prefill_tok_s_mean=eng.prefill_tok_s_mean)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(self.svc._progress(time.time() - 2, st=st) > 0, True)
            self.svc._progress(time.time() - 6, st=st)
        self.assertEqual(out.getvalue().count(" read  pp="), 1)   # 2 s since the last line: too soon
        self.assertIn("[server] s1 read  pp=1600/3838 410t/s 6s", out.getvalue())

    def test_prefill_rate_excludes_cached_tokens(self):
        import io
        import queue
        from types import SimpleNamespace
        engine = ProcessEngine.__new__(ProcessEngine)
        engine.proc = SimpleNamespace(stdin=io.StringIO(), poll=lambda: None)   # alive() asks it
        engine.lines = queue.Queue()
        engine.can_stop = False
        engine.max_context = 262144
        engine.prefill_tok_s_mean = 9999.0
        engine.lines.put("PP 10000 12000 2000 1000.0")  # 8000 cached, 2000 newly read in two seconds
        engine.lines.put("DONE 1 12000 4000 10 stop 0 0 8000")
        gen = engine.generate([1], 1, {}, threading.Event())
        self.assertIsNone(next(gen))
        self.assertEqual(engine.progress, (10000, 12000))
        self.assertEqual(engine.prefill_tok_s_mean, 1000.0)
        self.svc.engine = engine
        self.svc.status.update(busy=True, first_token=None)
        self.assertEqual(self.metrics()["live"]["prefill_tok_s_mean"], 1000.0)
        self.assertNotIn("prefill_tok_s", self.metrics()["live"])
        self.assertEqual(self.svc._prefill_tok_s_mean(), 1000.0)
        self.svc.status.update(first_token=time.time(), generated=1)
        self.assertEqual(self.svc._prefill_tok_s_mean(), 0.0)
        self.assertEqual(list(gen), [])
        self.assertEqual((engine.progress, engine.prefill_tok_s_mean), (None, None))
        timings = request_timings(12000, 1, engine.last)
        self.assertEqual(timings["prompt_per_second"], 1000.0)
        engine.lines.put("PP 8000 12000")
        engine.lines.put("DONE 0 12000 0 0 stop 0 0 12000")
        gen = engine.generate([1], 1, {}, threading.Event())
        next(gen)
        self.assertIsNone(engine.prefill_tok_s_mean)
        list(gen)
        self.svc.status["busy"] = False
        self.assertIsNone(self.metrics()["live"]["prefill_tok_s_mean"])

    def test_the_live_number_is_a_rate(self):
        live_samples, stop = [], threading.Event()

        def poll():                                   # what the stats page polls, at 10 ms
            while not stop.is_set():
                live = self.metrics()["live"]
                if live["state"] == "generating" and live["tok_s"] is not None:
                    live_samples.append((live["generated"], live["tok_s"]))
                time.sleep(0.01)

        body = json.dumps({"model": "basalt", "max_tokens": self.TOKENS, "temperature": 0,
                           "messages": [{"role": "user", "content": "hi"}]}).encode()
        watcher = threading.Thread(target=poll, daemon=True)
        watcher.start()
        t0 = time.time()
        try:
            with urllib.request.urlopen(urllib.request.Request(self.base + "/v1/chat/completions", data=body,
                                                               headers={"Content-Type": "application/json"}),
                                        timeout=30) as r:
                usage = json.loads(r.read())["usage"]
        finally:
            stop.set()
            watcher.join(2)
        true_rate = usage["completion_tokens"] / (time.time() - t0)
        self.assertGreaterEqual(len(live_samples), 3, "too few live readings to judge the readout")
        self.assertLess(max(s for _g, s in live_samples), 4 * true_rate,
                        f"live.tok_s peaked at {max(s for _g, s in live_samples):.1f} tok/s "
                        f"for a {true_rate:.1f} tok/s engine")
        self.assertEqual(self.metrics()["live"]["state"], "idle")
        self.assertIsNone(self.metrics()["live"]["tok_s"])

    def test_a_request_without_a_done_keeps_no_engine_counters(self):
        """An engine that dies mid-answer: the previous request's `last` must not become this row's decode rate."""
        class HalfDead(MockEngine):
            last = {"generated": 99, "prompt_tokens": 9, "prompt_ms": 10.0, "decode_ms": 100.0, "finish": "stop"}

            def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
                for i, t in enumerate(super().generate(ids, max_new, sampling, cancel, embeddings)):
                    if i == 3:
                        raise EngineDied("the engine stopped unexpectedly (exit code -9)")
                    yield t

        tok = ByteTokenizer()
        svc = Service(HalfDead(tok, "x" * self.TOKENS, max_context=CTX), tok,
                      ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            body = json.dumps({"model": "basalt", "max_tokens": self.TOKENS, "stream": True,
                               "messages": [{"role": "user", "content": "hi"}]}).encode()
            log = io.StringIO()
            req = urllib.request.Request(base + "/v1/chat/completions", data=body,
                                         headers={"Content-Type": "application/json"})
            with contextlib.redirect_stdout(log), urllib.request.urlopen(req, timeout=30) as r:
                text = r.read().decode()
            self.assertIn('"error"', text)
            self.assertIn("pp=?/?c  tg=3", log.getvalue())
            row = svc.metrics()["requests"][0]
            self.assertEqual(row["finish"], "error")
            self.assertEqual(row["output_tokens"], 3)
            self.assertIsNone(row["decode_tok_s"], "the previous request's counters were recorded as this one's")
        finally:
            httpd.shutdown()
            httpd.server_close()


class OwnPage(unittest.TestCase):
    """POST /load changes the server's state, so only JSON from the server's own page (or a trusted origin) may send it."""

    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.svc = Service(RecordingEngine(tok, "</think>\n\nhello", max_context=CTX), tok,
                          ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def req(self, path, body, headers=None, raw=None):
        h = {"Content-Type": "application/json", **(headers or {})}
        r = urllib.request.Request(self.base + path, data=raw if raw is not None else json.dumps(body).encode(), headers=h)
        try:
            with urllib.request.urlopen(r, timeout=30) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def test_only_server_s_own_page_may_control_the_model(self):
        code, _ = self.req("/load", None, {"Content-Type": "text/plain"}, raw=b"{}")
        self.assertEqual(code, 415)
        code, _ = self.req("/load", {}, {"Origin": "http://evil.example"})
        self.assertEqual(code, 403)
        host = self.base.split("://", 1)[1]
        code, _ = self.req("/load", {}, {"Origin": "http://" + host})
        self.assertEqual(code, 200)

    def test_they_need_the_key_when_one_is_set(self):
        self.svc.api_key = "secret"
        try:
            self.assertEqual(self.req("/load", {})[0], 401)
            self.assertEqual(self.req("/load", {}, {"Authorization": "Bearer secret"})[0], 200)
        finally:
            self.svc.api_key = ""

    def test_proxy_headers_do_not_make_a_page_server_s_own(self):
        # X-Forwarded-*, CF-Ray or CF-Connecting-IP say nothing about the page that sent the request - any web
        # page behind any proxy would otherwise control the model
        for extra in ({"X-Forwarded-Host": "proxy.example.com"}, {"CF-Ray": "1234567890"},
                      {"X-Forwarded-For": "203.0.113.9"}, {"CF-Connecting-IP": "203.0.113.9"}):
            code, _ = self.req("/load", {}, {"Origin": "https://proxy.example.com", **extra})
            self.assertEqual(code, 403, extra)
        # another port on the same host is another site (a local dev server's page)
        code, _ = self.req("/load", {}, {"Origin": "http://127.0.0.1:1"})
        self.assertEqual(code, 403)

    def test_a_trusted_origin_is_server_s_own_page(self):
        # the page behind a reverse proxy or tunnel: the config's trusted_origins
        self.svc.trusted_origins = ["https://host.example.com"]
        try:
            code, _ = self.req("/load", {}, {"Origin": "https://host.example.com"})
            self.assertEqual(code, 200)
            code, _ = self.req("/load", {}, {"Origin": "https://evil.example.com"})
            self.assertEqual(code, 403)
        finally:
            self.svc.trusted_origins = []

    def test_a_cors_origin_is_not_the_server_s_own_page(self):
        # --cors-origin opens llama.cpp's /models/load and /models/unload to a page, not these
        self.svc.cors_origins = ["https://chat.example.com"]
        try:
            for path in ("/load", "/unload", "/v1/load", "/v1/unload"):
                self.assertEqual(self.req(path, {}, {"Origin": "https://chat.example.com"})[0], 403, path)
        finally:
            self.svc.cors_origins = []


class WebApp(unittest.TestCase):
    """The stats page and its files, GET /metrics and the llama.cpp-style discovery endpoints."""

    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.svc = Service(RecordingEngine(tok, "</think>\n\nhello", max_context=CTX), tok,
                          ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()

    def get(self, path, headers=None, method="GET", body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, headers=headers or {}, method=method, data=data)
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, r.headers.get("Content-Type", ""), r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.headers.get("Content-Type", ""), e.read()

    def test_page_and_files(self):
        code, ctype, body = self.get("/")
        self.assertEqual(code, 200)
        self.assertIn("text/html", ctype)
        web = ROOT / "serve" / "web"
        for name in ("app.js", "favicon.svg", "favicon-32.png", "apple-touch-icon.png",
                     "app.css", "monitor_share.css", "chat_bench.css", "buddy.css", "rtl.css"):
            with self.subTest(name=name):   # relative (works behind a path-prefixed proxy), versioned by content hash
                v = hashlib.sha256((web / name).read_bytes()).hexdigest()[:10]
                self.assertIn(b'"web/' + name.encode() + b'?v=' + v.encode() + b'"', body)
        self.assertLess(body.index(b'"web/app.css?v='), body.index(b'"web/monitor_share.css?v='))
        self.assertLess(body.index(b'"web/monitor_share.css?v='), body.index(b'"web/chat_bench.css?v='))
        self.assertLess(body.index(b'"web/chat_bench.css?v='), body.index(b'"web/buddy.css?v='))
        self.assertLess(body.index(b'"web/buddy.css?v='), body.index(b'"web/rtl.css?v='))
        for path, want in (("/web/app.js", "javascript"), ("/web/app.css", "text/css"),
                           ("/web/monitor_share.css", "text/css"), ("/web/chat_bench.css", "text/css"), ("/web/rtl.css", "text/css"),
                           ("/web/mark.svg", "image/svg+xml"),
                           ("/web/favicon.svg", "image/svg+xml"), ("/web/favicon-32.png", "image/png"),
                           ("/web/apple-touch-icon.png", "image/png"), ("/web/salty-cards.webp", "image/webp"),
                           ("/web/buddy.css", "text/css"), ("/web/buddy-art.js", "javascript"), ("/web/salty-pixel.webp", "image/webp"),
                           ("/fonts/geist-latin-wght.woff2", "font/woff2"),
                           ("/fonts/geist-mono-latin-wght.woff2", "font/woff2")):
            with self.subTest(path=path):
                code, ctype, _ = self.get(path)
                self.assertEqual(code, 200)
                self.assertIn(want, ctype)

    def test_only_the_app_files_are_served(self):
        for path in ("/web/..%2Fserver.py", "/web/index.html", "/web/test.py", "/web/missing.png", "/fonts/..%2F..%2Fsetup.py",
                     "/fonts/missing.woff2", "/fonts/x.ttf"):
            with self.subTest(path=path):
                self.assertEqual(self.get(path)[0], 404)

    def test_metrics(self):
        data = json.dumps({"model": "basalt", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 5}).encode()
        urllib.request.urlopen(urllib.request.Request(self.base + "/v1/chat/completions", data=data,
                                                      headers={"Content-Type": "application/json"}), timeout=10).read()
        code, ctype, body = self.get("/metrics")
        self.assertEqual(code, 200)
        m = json.loads(body)
        for key in ("engine", "live", "requests", "hardware", "hardware_static", "history"):
            self.assertIn(key, m)
        self.assertEqual(m["engine"]["max_context"], CTX)
        self.assertEqual(m["live"]["state"], "idle")
        self.assertEqual(m["requests"][0]["output_tokens"], 5)

    def test_model_discovery_and_props(self):
        svc = self.svc
        previous = svc.engine.max_context, svc.vision, svc.sampling_defaults
        try:
            svc.engine.max_context = 262144
            svc.sampling_defaults = {"temperature": 1.0, "repetition_penalty": 1.1}
            for vision in (None, object()):
                svc.vision = vision
                for path in ("/models", "/v1/models"):
                    code, _, body = self.get(path)
                    self.assertEqual(code, 200)
                    models = json.loads(body)["data"]
                    self.assertEqual(len(models), 1)
                    model = models[0]
                    self.assertEqual(model["id"], svc.model)
                    self.assertEqual(model["status"]["value"], "loaded")
                    self.assertEqual(model["meta"]["n_ctx"], 262144)
                    self.assertEqual(model["architecture"]["input_modalities"],
                                     ["text", "image"] if vision else ["text"])
                    self.assertEqual((model["can_remove"], model["source"]), (False, "preset"))
                code, _, body = self.get("/props?model=" + svc.model + "&autoload=false")
                self.assertEqual(code, 200)
                props = json.loads(body)
                self.assertEqual(props["default_generation_settings"]["n_ctx"], 262144)
                self.assertEqual(props["default_generation_settings"]["params"],
                                 {"temperature": 1.0, "repeat_penalty": 1.1, "n_predict": -1})
                self.assertEqual(props["chat_template"], (ROOT / "serve/chat_template.jinja").read_text(encoding="utf-8"))
                self.assertEqual(props["modalities"]["vision"], vision is not None)
                self.assertEqual(props["total_slots"], 1)
                self.assertFalse(props["models_autoload"])
                self.assertNotIn("role", props)                    # one model: llama-server's model mode
            self.assertNotIn("role", json.loads(self.get("/props")[2]))
            self.assertEqual(self.get("/props?model=not-loaded&autoload=true")[0], 404)
        finally:
            svc.engine.max_context, svc.vision, svc.sampling_defaults = previous

    def test_discovery_needs_the_api_key(self):
        self.svc.api_key = "secret"
        try:
            for path in ("/models", "/v1/models", "/props", "/slots"):
                self.assertEqual(self.get(path)[0], 401)
                self.assertEqual(self.get(path, {"Authorization": "Bearer secret"})[0], 200)
        finally:
            self.svc.api_key = ""

    def test_build_model_path_and_slot_status(self):
        engine = self.svc.engine
        engine.model_path = "models/example.gguf"
        self.svc.build = {"version": "0.1.21", "commit": "4503d9a78a"}   # the binary's --version, read once at start
        try:
            props = json.loads(self.get("/props")[2])
            self.assertEqual(props["model_path"], engine.model_path)
            self.assertEqual(props["build_info"], "basalt 0.1.21")
            for busy in (True, False):
                with self.svc.status_lock:
                    self.svc.status["busy"] = busy
                code, _, body = self.get("/slots")
                self.assertEqual(code, 200)
                rows = json.loads(body)
                self.assertEqual(len(rows), 1)
                self.assertEqual({k: rows[0][k] for k in ("id", "n_ctx", "is_processing")},
                                 {"id": 0, "n_ctx": CTX, "is_processing": busy})
                self.assertEqual(rows[0]["state"], "prefill" if busy else "idle")
        finally:
            with self.svc.status_lock:
                self.svc.status["busy"] = False
            del engine.model_path, self.svc.build
        props = json.loads(self.get("/props")[2])
        self.assertNotIn("build_info", props)
        self.assertNotIn("model_path", props)

    def test_discovery_does_not_restart_a_dead_engine(self):
        self.svc.engine.alive = lambda: False
        try:
            for path in ("/models", "/v1/models"):
                code, _, body = self.get(path)
                self.assertEqual(code, 200)
                self.assertEqual(json.loads(body)["data"][0]["status"]["value"], "unloaded")
            self.assertEqual(self.get("/props")[0], 503)
            self.assertEqual(json.loads(self.get("/slots")[2]), [])
        finally:
            del self.svc.engine.alive

    def test_no_model_files_are_downloaded_or_deleted(self):
        for method, body in (("POST", {"model": "org/repo:Q4_K_M"}), ("DELETE", None)):
            code, _, raw = self.get("/models", {"Content-Type": "application/json"}, method, body)
            self.assertEqual(code, 501, method)
            self.assertIn("basalt does not", json.loads(raw)["error"]["message"])

    def test_no_tools_are_run_on_the_server(self):
        # llama-server's answer without --tools: the app takes the 403 as "disabled" and stops asking
        for method, body in (("GET", None), ("POST", {"tool": "read_file", "params": {"path": "/etc/passwd"}})):
            code, _, raw = self.get("/tools", {"Content-Type": "application/json"}, method, body)
            self.assertEqual((code, json.loads(raw)["error"]["type"]), (403, "feature_disabled"), method)
        self.svc.api_key = "secret"
        try:
            self.assertEqual(self.get("/tools")[0], 401)
            self.assertEqual(self.get("/tools", {"Authorization": "Bearer secret"})[0], 403)
        finally:
            self.svc.api_key = ""

    def test_streams_are_not_kept_to_resume(self):
        code, _, raw = self.get("/v1/streams/lookup", {"Content-Type": "application/json"}, "POST", {"conv_ids": ["x"]})
        self.assertEqual((code, json.loads(raw)), (200, []))
        code, _, raw = self.get("/v1/stream?conv_id=x", method="DELETE")
        self.assertEqual((code, json.loads(raw)), (200, {"success": True}))
        self.assertEqual(self.get("/v1/other", method="DELETE")[0], 404)
        self.svc.api_key = "secret"
        try:
            self.assertEqual(self.get("/v1/stream?conv_id=x", method="DELETE")[0], 401)
            self.assertEqual(self.get("/v1/stream?conv_id=x", {"Authorization": "Bearer secret"}, "DELETE")[0], 200)
        finally:
            self.svc.api_key = ""

    def test_metrics_need_the_key_when_one_is_set(self):
        self.svc.api_key = "secret"
        try:
            self.assertEqual(self.get("/metrics")[0], 401)
            self.assertEqual(self.get("/metrics", {"Authorization": "Bearer secret"})[0], 200)
            self.assertEqual(self.get("/")[0], 200)                  # the page itself asks for the key
        finally:
            self.svc.api_key = ""


class ClockedEngine(MockEngine):
    """The mock engine with ProcessEngine's clock and a conversation cache holding the first REUSED tokens."""
    REUSED = 5

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        n = 0
        try:
            for t in super().generate(ids, max_new, sampling, cancel, embeddings):
                n += 1
                yield t
        finally:          # as ProcessEngine reads its DONE line: also when the server closes the request at a stop token
            self.last = {"generated": n, "prompt_tokens": len(ids), "prompt_ms": 40.0, "decode_ms": 20.0 * n,
                         "finish": "stop", "reused": min(self.REUSED, len(ids)), "hits": 9, "lookups": 10}


class UsageAndStatus(unittest.TestCase):
    """Cached-token usage fields, llama.cpp timings and GET /v1/status."""

    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine = ClockedEngine(tok, "</think>\n\nok", max_context=CTX)
        cls.svc = Service(cls.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def request(self, path, body=None):
        req = urllib.request.Request(self.base + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read()

    def chat(self, path, stream=False):
        body = {"model": "basalt", "max_tokens": 20, "messages": [{"role": "user", "content": "hi"}], "stream": stream}
        status, raw = self.request(path, body)
        self.assertEqual(status, 200)
        if not stream:
            return json.loads(raw)
        return [json.loads(line[6:]) for line in raw.decode().splitlines()
                if line.startswith("data: {")]

    def preflight(self, path, origin="https://chat.example.com"):
        req = urllib.request.Request(self.base + path, method="OPTIONS",
                                     headers={"Origin": origin, "Access-Control-Request-Method": "POST",
                                              "Access-Control-Request-Headers": "authorization, content-type"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.headers

    def test_cors_is_off_by_default(self):
        # OPTIONS is answered, but without cors_origins no page of another origin is let in
        status, h = self.preflight("/v1/chat/completions")
        self.assertEqual(status, 204)
        self.assertIsNone(h.get("Access-Control-Allow-Origin"))
        with urllib.request.urlopen(self.base + "/health", timeout=10) as r:
            self.assertIsNone(r.headers.get("Access-Control-Allow-Origin"))

    def test_cors_for_the_configured_origins_on_the_api_only(self):
        self.svc.cors_origins = ["https://chat.example.com"]
        try:
            status, h = self.preflight("/v1/chat/completions")
            self.assertEqual((status, h.get("Access-Control-Allow-Origin")), (204, "https://chat.example.com"))
            self.assertIn("OPTIONS", h.get("Access-Control-Allow-Methods", ""))
            self.assertIn("authorization", h.get("Access-Control-Allow-Headers", ""))
            self.assertIsNone(self.preflight("/v1/chat/completions", "https://evil.example.com")[1]
                              .get("Access-Control-Allow-Origin"))
            self.assertIn("DELETE", h.get("Access-Control-Allow-Methods", ""))      # llama.cpp's DELETE /v1/stream
            # llama.cpp's routes outside /v1 that its web UI calls from its own site
            for path in ("/props", "/models", "/models/load", "/models/unload", "/models/sse", "/slots", "/tools"):
                self.assertEqual(self.preflight(path)[1].get("Access-Control-Allow-Origin"), "https://chat.example.com", path)
                self.assertIsNone(self.preflight(path, "https://evil.example.com")[1].get("Access-Control-Allow-Origin"), path)
            # never on the server's own controls (/unload, ...), the stats or the page
            for path in ("/unload", "/load", "/metrics", "/"):
                self.assertIsNone(self.preflight(path)[1].get("Access-Control-Allow-Origin"), path)
            for path in ("/v1/models", "/props", "/models", "/slots"):
                req = urllib.request.Request(self.base + path, headers={"Origin": "https://chat.example.com"})
                with urllib.request.urlopen(req, timeout=10) as r:
                    self.assertEqual(r.headers.get("Access-Control-Allow-Origin"), "https://chat.example.com", path)
            self.svc.cors_origins = ["*"]
            self.assertEqual(self.preflight("/v1/messages", "https://any.example.com")[1]
                             .get("Access-Control-Allow-Origin"), "*")
        finally:
            self.svc.cors_origins = []

    def test_sse_is_not_buffered_by_proxies(self):
        req = urllib.request.Request(self.base + "/v1/chat/completions", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"model": "basalt", "stream": True,
                                                      "messages": [{"role": "user", "content": "hi"}]}).encode())
        with urllib.request.urlopen(req, timeout=30) as r:
            self.assertEqual(r.headers.get("X-Accel-Buffering"), "no")
            r.read()

    def test_origin_lists_are_checked(self):
        from serve.security import origins_of
        self.assertEqual(origins_of(None, "k", True), [])
        self.assertEqual(origins_of("https://a.example.com/", "k", False), ["https://a.example.com"])
        self.assertEqual(origins_of(["*", "http://localhost:3000"], "k", True), ["*", "http://localhost:3000"])
        for bad in ("*", "a.example.com", "https://a.example.com/path", "https://*.example.com", 5):
            with self.assertRaises(SystemExit):
                origins_of(bad, "k", False)

    def test_openai(self):
        b = self.chat("/v1/chat/completions")
        u, t = b["usage"], b["timings"]
        self.assertEqual(u["prompt_tokens_details"]["cached_tokens"], ClockedEngine.REUSED)
        self.assertEqual(t["cache_n"], ClockedEngine.REUSED)
        self.assertEqual(t["prompt_n"] + t["cache_n"], u["prompt_tokens"])
        self.assertEqual(t["predicted_n"], u["completion_tokens"])
        self.assertAlmostEqual(t["prompt_per_second"], t["prompt_n"] / 0.040, delta=0.1)
        self.assertAlmostEqual(t["predicted_per_second"], 50.0, delta=0.1)            # 20 ms a token

    def test_openai_stream(self):
        last = self.chat("/v1/chat/completions", stream=True)[-1]
        self.assertEqual(last["usage"]["prompt_tokens_details"]["cached_tokens"], ClockedEngine.REUSED)
        self.assertEqual(last["timings"]["cache_n"], ClockedEngine.REUSED)

    def test_responses_timings(self):
        for stream in (False, True):
            for limit, want in ((20, "completed"), (1, "incomplete")):
                with self.subTest(stream=stream, max_output_tokens=limit):
                    body = {"model": "basalt", "input": "hi", "max_output_tokens": limit, "stream": stream}
                    status, raw = self.request("/v1/responses", body)
                    self.assertEqual(status, 200)
                    if stream:
                        events = [json.loads(line[6:]) for line in raw.decode().splitlines()
                                  if line.startswith("data: {")]
                        for event in events[:-1]:
                            self.assertNotIn("timings", event)
                            self.assertNotIn("timings", event.get("response", {}))
                        self.assertEqual(events[-1]["type"], f"response.{want}")
                        b = events[-1]["response"]
                        self.assertNotIn("timings", b)
                        t = events[-1]["timings"]
                    else:
                        b = json.loads(raw)
                        t = b["timings"]
                    self.assertEqual(b["status"], want)
                    u = b["usage"]
                    self.assertEqual(t["cache_n"], ClockedEngine.REUSED)
                    self.assertEqual(t["prompt_n"] + t["cache_n"], u["input_tokens"])
                    self.assertEqual(t["predicted_n"], u["output_tokens"])
                    self.assertEqual(t["prompt_ms"], 40.0)

    def test_anthropic(self):
        b = self.chat("/v1/messages")
        u, t = b["usage"], b["timings"]
        self.assertEqual(u["cache_read_input_tokens"], ClockedEngine.REUSED)
        self.assertEqual(u["input_tokens"] + u["cache_read_input_tokens"], len(self.engine.last_prompt))
        self.assertGreater(u["output_tokens"], 0)
        self.assertEqual(t["cache_n"], ClockedEngine.REUSED)
        self.assertEqual(t["prompt_n"] + t["cache_n"], u["input_tokens"] + u["cache_read_input_tokens"])
        self.assertEqual(t["predicted_n"], u["output_tokens"])
        self.assertAlmostEqual(t["predicted_per_second"], 50.0, delta=0.1)            # 20 ms a token

    def test_anthropic_stream(self):
        delta = next(e for e in self.chat("/v1/messages", stream=True) if e["type"] == "message_delta")
        self.assertEqual(delta["usage"]["cache_read_input_tokens"], ClockedEngine.REUSED)
        self.assertEqual(delta["timings"]["cache_n"], ClockedEngine.REUSED)

    def test_v1_status(self):
        self.chat("/v1/chat/completions")
        status, raw = self.request("/v1/status")
        self.assertEqual(status, 200)
        s = json.loads(raw)
        self.assertEqual(s["model"], self.svc.model)
        self.assertEqual(s["context"]["max_positions"], CTX)
        self.assertEqual(s["concurrency"]["serving"], 1)
        self.assertFalse(s["vision"]["available"])
        self.assertEqual(s["activity"]["in_flight"], 0)
        self.assertGreaterEqual(s["activity"]["requests"], 1)
        self.assertEqual(s["last_timings"]["cache_n"], ClockedEngine.REUSED)
        self.assertIn("at", s["last_timings"])
        self.assertIsNone(s["context"]["elastic_kv_ceiling"])             # an engine without an elastic KV

    def test_v1_status_needs_no_history(self):
        from serve.util.telemetry import Telemetry
        tel = Telemetry.__new__(Telemetry)
        tel.lock = threading.Lock()
        tel.now = {"gpus": [{"mem_used": 3 << 20}], "ram_used": 2 << 30, "ram_total": 8 << 30}
        tel.static = {"gpus": [{"name": "card"}]}
        self.addCleanup(setattr, self.svc, "telemetry", self.svc.telemetry)
        self.svc.telemetry = tel
        machine = self.svc.v1_status()["machine"]
        self.assertEqual(machine["gpu"]["name"], "card")
        self.assertEqual(machine["gpu"]["used_mib"], 3)
        self.assertEqual(machine["ram"], {"used_gib": 2, "total_gib": 8})

    def test_v1_status_elastic_kv_ceiling(self):
        """The ceiling is the engine's latest INFO elastic_kv_ceiling, as it moves."""
        self.assertFalse(hasattr(self.engine, "info"))                    # the mock reports no facts
        self.addCleanup(delattr, self.engine, "info")
        for cells in (180224, 179968):
            self.engine.info = {"elastic_kv_ceiling": cells}
            self.assertEqual(json.loads(self.request("/v1/status")[1])["context"]["elastic_kv_ceiling"], cells)

    def test_no_clock(self):
        """An engine without a clock (MockEngine): no timings, nothing cached."""
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "</think>\n\nok", max_context=CTX), tok,
                      ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        try:
            data = json.dumps({"model": "basalt", "max_tokens": 5, "messages": [{"role": "user", "content": "hi"}]}).encode()
            req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions", data=data,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                b = json.loads(r.read())
            self.assertNotIn("timings", b)
            self.assertEqual(b["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
            self.assertIsNone(svc.v1_status()["last_timings"])
        finally:
            httpd.shutdown()
            httpd.server_close()


class TimingsDrafts(unittest.TestCase):
    """`timings` carries the speculative draft counts only when the engine reported them."""

    def test_draft_fields(self):
        base = {"prompt_ms": 100.0, "decode_ms": 200.0, "generated": 20, "reused": 4}
        t = request_timings(24, 20, dict(base, drafts_offered=15, drafts_accepted=11))
        self.assertEqual((t["draft_n"], t["draft_n_accepted"]), (15, 11))
        self.assertEqual((t["prompt_n"], t["cache_n"]), (20, 4))
        self.assertNotIn("draft_n", request_timings(24, 20, base))
        self.assertIsNone(request_timings(24, 20, {}))
