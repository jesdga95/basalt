"""Engine restart, the shared GPU, status handover, lost steps and small helper edge cases."""
from __future__ import annotations

import io
import json
import shutil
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

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))   # the real tokenizer
from serve.frontend import ChatTemplate  # noqa: E402
from serve.engine.errors import EngineDied  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.process import ProcessEngine  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402
from serve.tests.test_server import CTX, ROOT  # noqa: E402


class UnloadableEngine(MockEngine):
    """A mock engine that can be stopped and started again like ProcessEngine (alive / unload / restart)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.running, self.unloaded, self.starts = True, False, 0

    def alive(self):
        return self.running

    def unload(self):
        self.running, self.unloaded = False, True

    def restart(self):
        self.running, self.unloaded = True, False
        self.starts += 1


class SharingTheGpu(unittest.TestCase):
    """Idle unload, POST /unload and /load, the free-VRAM guard and the before_load hook (all off by default)."""

    def setUp(self):
        tok = ByteTokenizer()
        self.engine = UnloadableEngine(tok, "</think>\n\nok", max_context=CTX)
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.svc.min_free_vram_wait_s = 3.0                 # a refused load still waits, just not for 15 s
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def req(self, path, body=None):
        r = urllib.request.Request(self.base + path, data=None if body is None else json.dumps(body).encode(),
                                   headers={"Content-Type": "application/json"}, method="GET" if body is None else "POST")
        try:
            with urllib.request.urlopen(r, timeout=30) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def chat(self):
        return self.req("/v1/chat/completions", {"model": "basalt", "messages": [{"role": "user", "content": "hi"}]})

    def test_unload_then_the_next_request_loads(self):
        self.assertEqual(self.req("/unload", {}), (200, {"status": "unloaded"}))
        self.assertFalse(self.engine.alive())
        self.assertEqual(self.req("/health")[1]["loaded"], False)
        self.assertEqual(self.req("/v1/models")[1]["data"][0]["status"]["value"], "unloaded")
        self.assertEqual(self.req("/unload", {}), (200, {"status": "not loaded"}))
        s, b = self.chat()
        self.assertEqual(s, 200)
        self.assertEqual(b["choices"][0]["message"]["content"], "ok")
        self.assertEqual(self.engine.starts, 1)
        self.assertEqual(self.req("/health")[1]["loaded"], True)

    def test_load_endpoint(self):
        self.svc.unload()
        self.assertEqual(self.req("/load", {}), (200, {"status": "loaded"}))
        self.assertTrue(self.engine.alive())
        self.assertEqual(self.req("/load", {}), (200, {"status": "loaded"}))
        self.assertEqual(self.engine.starts, 1)

    def test_unload_refused_while_a_request_runs(self):
        with self.svc.fifo:
            self.assertEqual(self.svc.unload(), "busy")
        self.assertTrue(self.engine.alive())

    def test_idle_unload(self):
        self.svc.idle_unload_s = 1
        self.svc.last_request_at = time.time()
        self.assertEqual(self.svc.unload(idle_for=1), "busy")       # a request just now: not idle yet
        self.svc.start_idle_unload()
        deadline = time.time() + 10
        while self.engine.alive() and time.time() < deadline:
            time.sleep(0.1)
        self.assertFalse(self.engine.alive())
        self.assertEqual(self.chat()[0], 200)

    def test_min_free_vram_refuses_to_load(self):
        self.svc.min_free_vram_mib = 8000
        self.svc.free_vram_mib = lambda: 2000
        self.svc.unload()
        t0 = time.time()
        s, b = self.chat()
        self.assertEqual(s, 503)
        self.assertIn("in use by another program", b["error"]["message"])
        self.assertFalse(self.engine.alive())
        self.assertGreater(time.time() - t0, 2.5)                   # waited its min_free_vram_wait_s for memory first
        self.svc.free_vram_mib = lambda: 9000
        self.assertEqual(self.chat()[0], 200)

    def test_min_free_vram_unreadable_loads(self):
        self.svc.min_free_vram_mib = 8000
        self.svc.free_vram_mib = lambda: None                       # no NVML: never refuse
        self.svc.unload()
        self.assertEqual(self.chat()[0], 200)

    def test_ram_reclaim_wait_settles_before_engine_start(self):
        readings = iter([49500, 62000, 80000, 80000, 80000])
        seen_at_start = []
        last = [49500]

        def fake_ram():
            try:
                last[0] = next(readings)
            except StopIteration:
                pass
            return last[0]

        self.svc.RAM_RECLAIM_POLL_S = 0.01
        self.svc.RAM_RECLAIM_MAX_S = 1.0
        self.svc.free_ram_mib = fake_ram
        orig_restart = self.engine.restart
        self.engine.restart = lambda *a, **kw: (seen_at_start.append(last[0]), orig_restart(*a, **kw))
        self.svc.unload()
        self.assertEqual(self.chat()[0], 200)
        self.assertEqual(seen_at_start, [80000])

    def test_ram_reclaim_wait_does_not_delay_steady_ram(self):
        calls = []

        def steady_ram():
            calls.append(1)
            return 80000

        self.svc.RAM_RECLAIM_POLL_S = 0.01
        self.svc.RAM_RECLAIM_MAX_S = 1.0
        self.svc.free_ram_mib = steady_ram
        self.svc.unload()
        self.assertEqual(self.chat()[0], 200)
        self.assertEqual(len(calls), 2)

    def test_ram_reclaim_wait_aborts_when_stopping(self):
        readings = iter([49500, 62000, 70000, 80000])
        self.svc.RAM_RECLAIM_POLL_S = 0.05
        self.svc.RAM_RECLAIM_MAX_S = 2.0

        class FakeVision:
            running = False
            restarts = 0

            def alive(self):
                return self.running

            def restart(self):
                self.restarts += 1
                self.running = True

            def unload(self):
                self.running = False

        vision = FakeVision()
        self.svc.vision = vision

        def rising_ram():
            v = next(readings, 80000)
            if v == 62000:
                self.svc.stop()
            return v

        self.svc.free_ram_mib = rising_ram
        self.svc.unload()
        from serve.engine.errors import EngineDied
        with self.assertRaises(EngineDied):
            self.svc._ensure_loaded()
        self.assertEqual(vision.restarts, 0)
        self.assertFalse(self.engine.alive())
    def test_min_free_vram_wait_without_limit_loads_when_the_memory_returns(self):
        self.svc.min_free_vram_mib = 8000
        self.svc.min_free_vram_wait_s = 0                           # no ceiling: the request waits it out
        seen = threading.Event()                                    # the first low reading: the wait is running

        def card_full():
            seen.set()
            return 2000
        self.svc.free_vram_mib = card_full
        self.svc.unload()

        def frees_once_the_wait_has_seen_it():
            seen.wait(10)
            self.svc.free_vram_mib = lambda: 9000
        threading.Thread(target=frees_once_the_wait_has_seen_it, daemon=True).start()
        s, _ = self.chat()
        self.assertEqual(s, 200)
        self.assertTrue(self.engine.alive())
        self.assertTrue(seen.is_set())                              # it waited on a full card, and woke on the memory

    def test_min_free_vram_wait_without_limit_ends_at_shutdown(self):
        self.svc.min_free_vram_mib = 8000
        self.svc.min_free_vram_wait_s = 0
        seen = threading.Event()

        def card_full():
            seen.set()
            return 2000
        self.svc.free_vram_mib = card_full
        self.svc.unload()

        def stops_once_the_wait_has_seen_it():
            seen.wait(10)
            self.svc.stop()
        threading.Thread(target=stops_once_the_wait_has_seen_it, daemon=True).start()
        s, b = self.chat()
        self.assertEqual(s, 503)
        self.assertIn("stopping", b["error"]["message"])
        self.assertFalse(self.engine.alive())
        self.assertTrue(seen.is_set())                              # the stop landed inside the wait, not before it

    def test_before_load_runs_first(self):
        mark = Path(tempfile.mkdtemp()) / "ran"
        self.svc.before_load = [sys.executable, "-c", f"open({str(mark)!r}, 'w').close()"]
        self.svc.unload()
        self.assertFalse(mark.exists())
        self.assertEqual(self.chat()[0], 200)
        self.assertTrue(mark.exists())

    def test_vision_encoder_unloads_and_starts_first(self):
        order = []

        class FakeVision:
            running = True

            def alive(self):
                return self.running

            def unload(self):
                self.running = False

            def restart(self):
                order.append("vision")
                self.running = True

        engine_restart = self.engine.restart
        self.engine.restart = lambda: (order.append("engine"), engine_restart())
        self.svc.vision = FakeVision()
        self.assertEqual(self.svc.unload(), "unloaded")
        self.assertFalse(self.svc.vision.alive())
        self.assertEqual(self.chat()[0], 200)
        self.assertEqual(order, ["vision", "engine"])             # the encoder first, as at a start
        self.assertTrue(self.svc.vision.alive())

    def test_crashed_vision_sidecar_restarts_for_next_image(self):
        td = Path(tempfile.mkdtemp(prefix="basalt-vision-recover-"))
        self.addCleanup(lambda: shutil.rmtree(td, ignore_errors=True))

        class CrashingSidecar:
            mode = "cpu"
            running = True
            restarts = 0
            failed_once = False

            def alive(self):
                return self.running

            def read(self, sources, allowed=None):
                return [b"png" for _ in sources]

            def encode(self, datas):
                if not self.running:
                    raise ValueError("the image could not be read: the vision encoder stopped")
                if not self.failed_once:
                    self.failed_once = True
                    self.running = False
                    raise ValueError("the image could not be read: the vision encoder stopped")
                out = td / "ok.sve"
                out.write_bytes(b"SVE1")
                return out, [4 for _ in datas]

            def restart(self):
                self.restarts += 1
                self.running = True

        self.svc.vision = CrashingSidecar()
        # Engine is already loaded and holding VRAM; restarting only the vision sidecar must not trip
        # min_free_vram_mib or re-run before_load.
        mark = td / "before_load_ran"
        self.svc.before_load = [sys.executable, "-c", f"open({str(mark)!r}, 'w').close()"]
        self.svc.min_free_vram_mib = 8000
        self.svc.free_vram_mib = lambda: 500
        img_req = {
            "model": "basalt",
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                {"type": "text", "text": "describe"},
            ]}],
        }
        s1, b1 = self.req("/v1/chat/completions", img_req)
        self.assertEqual(s1, 400, b1)
        self.assertIn("the vision encoder stopped", b1["error"]["message"])
        self.assertFalse(self.svc.vision.alive())

        s2, b2 = self.req("/v1/chat/completions", img_req)
        self.assertEqual(s2, 200, b2)
        self.assertEqual(self.svc.vision.restarts, 1)
        self.assertEqual(self.engine.starts, 0)
        self.assertFalse(mark.exists())
        self.assertTrue(self.svc.vision.alive())

        # A request that already passed load() before the sidecar died still restarts it inside _encode_media().
        self.svc.vision.running = False
        ids, _, _ = self.svc.prepare(
            [{"role": "user", "content": [
                {"type": "image", "source": "data:image/png;base64,AA=="},
                {"type": "text", "text": "describe"},
            ]}],
            None, {}, 32,
        )
        self.assertTrue(ids)
        self.assertEqual(self.svc.vision.restarts, 2)
        self.assertFalse(mark.exists())
        self.assertTrue(self.svc.vision.alive())

    def test_off_by_default(self):
        self.assertEqual((self.svc.idle_unload_s, self.svc.min_free_vram_mib, self.svc.before_load), (0, 0, None))
        self.assertEqual(self.req("/health")[1]["loaded"], True)


class StatusHandover(unittest.TestCase):
    """An aborted stream must not record the status of the request waiting on the fifo; the fifo here releases
    that waiter as early as possible."""

    def test_abort_then_the_next_request(self):
        tok = ByteTokenizer()
        second_running = threading.Event()

        class Engine(MockEngine):
            calls = 0

            def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
                Engine.calls += 1
                me = Engine.calls
                for i, t in enumerate(super().generate(ids, max_new, sampling, cancel, embeddings)):
                    if me == 2 and i == 2:
                        second_running.set()        # the second request has its status and two tokens noted
                    yield t

        class SlowRelease:
            """A Lock whose release waits (briefly) until the thread it let in has started generating."""

            def __init__(self):
                self.lock, self.armed = threading.Lock(), False

            def acquire(self, blocking=True, timeout=-1):
                return self.lock.acquire(blocking, timeout)

            def __enter__(self):
                self.lock.acquire()

            def __exit__(self, *exc):
                self.lock.release()
                if self.armed:
                    self.armed = False
                    second_running.wait(5)

            def release(self):
                self.lock.release()

        svc = Service(Engine(tok, "</think>\n\n" + "y" * 40, max_context=CTX), tok,
                      ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        svc.fifo = SlowRelease()
        ids = tok.encode("hi")
        first = svc.run(ids, True, None, 30, {}, threading.Event())
        for _ in range(5):
            next(first)                                 # mid-answer
        out, errors = [], []

        def second():
            try:
                out.extend(svc.run(ids, True, None, 20, {}, threading.Event()))
            except Exception as e:                      # noqa: BLE001 - the crash this test is about
                errors.append(e)

        waiter = threading.Thread(target=second)
        waiter.start()
        deadline = time.time() + 5
        while svc.status.get("queued") != 1 and time.time() < deadline:
            time.sleep(0.005)
        self.assertEqual(svc.status.get("queued"), 1, "the second request never queued")
        svc.fifo.armed = True
        first.close()                                   # the client went away: GeneratorExit in the first request
        waiter.join(10)
        self.assertFalse(waiter.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(out[-1][0], "done")
        self.assertEqual(out[-1][1]["completion_tokens"], 20)
        rows = list(svc.history)
        self.assertEqual([r["finish"] for r in rows], ["disconnect", "length"])
        self.assertTrue(0 < rows[0]["output_tokens"] < 30, rows)     # where the first one stopped, not the second's
        self.assertEqual(rows[1]["output_tokens"], 20)
        self.assertEqual(svc.requests_done, 2)
        self.assertFalse(svc.status["busy"])
        self.assertNotIn("tail", svc.status)


FAKE_ENGINE = '''import pathlib, sys, time
gate = pathlib.Path(sys.argv[sys.argv.index("--gate") + 1])
print("INFO engine=0.0.0", flush=True)
while not gate.exists():                     # the test says when the engine is "ready"
    time.sleep(0.01)
print("READY 4096 stop", flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
'''

FAKE_ENGINE_REFUSES = '''import pathlib, sys, time
with open(sys.argv[sys.argv.index("--starts") + 1], "a") as f:
    f.write("x")
if pathlib.Path(sys.argv[sys.argv.index("--refuse") + 1]).exists():   # what was asked does not fit (kExitSettingsRefused)
    sys.exit(78)
''' + FAKE_ENGINE.split("\n", 1)[1]

FAKE_ENGINE_FAIL_ONCE = '''import pathlib, sys, time
fail = pathlib.Path(sys.argv[sys.argv.index("--fail") + 1])
if fail.exists():                            # this start fails before READY (as one next to a dying engine did)
    fail.unlink()
    sys.exit(1)
''' + FAKE_ENGINE.split("\n", 1)[1]


class RestartWindow(unittest.TestCase):
    """While the engine restarts it is not alive, and a request meeting max_context 0 gets a 503, not a 400."""

    def test_not_alive_until_ready(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as d:
            script, gate = Path(d) / "fake_engine.py", Path(d) / "ready"
            script.write_text(FAKE_ENGINE, encoding="utf-8")
            real = subprocess.Popen
            with mock.patch.object(subprocess, "Popen",
                                   lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
                gate.touch()
                eng = ProcessEngine("basalt", ["--gate", str(gate)])
                try:
                    self.assertEqual(eng.max_context, 4096)
                    self.assertTrue(eng.alive())
                    gate.unlink()
                    old = eng.proc
                    old.kill()
                    old.wait(10)
                    deadline = time.time() + 10
                    while not getattr(eng, "ended", False) and time.time() < deadline:
                        time.sleep(0.01)                  # the server has noticed: its output closed
                    self.assertFalse(eng.alive())
                    t = threading.Thread(target=eng.restart)
                    t.start()
                    deadline = time.time() + 10
                    while eng.proc is old and time.time() < deadline:
                        time.sleep(0.005)
                    self.assertIsNot(eng.proc, old, "restart never started the engine")
                    time.sleep(0.2)                       # the new engine is up, but has not said READY
                    self.assertEqual(eng.max_context, 0)
                    self.assertFalse(eng.alive(), "alive before READY: a request would plan with context 0")
                    gate.touch()
                    t.join(10)
                    self.assertFalse(t.is_alive())
                    self.assertTrue(eng.alive())
                    self.assertEqual(eng.max_context, 4096)
                    # restart() kills the running engine first; its output thread ending later must not mark the new one dead
                    eng.restart()
                    time.sleep(0.5)
                    self.assertTrue(eng.alive())
                    self.assertEqual(eng.max_context, 4096)
                finally:
                    gate.touch()
                    eng.unload()

    def test_no_gpu_after_restarts_backs_off_then_reenumerates(self):
        from serve.engine.errors import EngineStartError

        eng = ProcessEngine("basalt", [], lazy=True)
        proc = mock.Mock(returncode=2)
        proc.poll.return_value = 2
        reason = "gpu 0: CUDA sees 0 of the 1 GPUs chosen (cudaGetDeviceCount: cudaErrorNoDevice)"

        def missing():
            eng.proc = proc
            raise EngineStartError(reason, "engine.log")

        with mock.patch.object(eng, "close"), mock.patch.object(eng, "_start", side_effect=missing) as start, \
                mock.patch("serve.engine.process.time.sleep"), mock.patch("serve.engine.process.time.monotonic", return_value=1) as clock:
            with self.assertRaisesRegex(EngineStartError, "cudaErrorNoDevice.*recreate the container"):
                eng.restart(tries=2)
            self.assertEqual(start.call_count, 2)
            with self.assertRaisesRegex(EngineStartError, "Retry in"):
                eng.restart()
            self.assertEqual(start.call_count, 2)
            self.assertFalse(eng.starting or eng.loading)
            clock.return_value += eng.RESTART_RETRY_S
            start.side_effect = None
            eng.restart()
            self.assertEqual(start.call_count, 3)
            self.assertIsNone(eng._gpu_retry)

    def test_restart_retries_a_start_that_fails(self):
        """restart() retries a start that exits before READY (VRAM of a dead engine may not be free yet)."""
        from unittest import mock
        with tempfile.TemporaryDirectory() as d:
            script, gate, fail = Path(d) / "fake_engine.py", Path(d) / "ready", Path(d) / "fail_once"
            script.write_text(FAKE_ENGINE_FAIL_ONCE, encoding="utf-8")
            real = subprocess.Popen
            with mock.patch.object(subprocess, "Popen",
                                   lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)), \
                 mock.patch.object(ProcessEngine, "RESTART_RETRY_S", 0.0):
                gate.touch()
                eng = ProcessEngine("basalt", ["--gate", str(gate), "--fail", str(fail)])
                try:
                    self.assertEqual(eng.max_context, 4096)
                    self.assertEqual(eng.known_ctx, 4096)
                    fail.touch()                          # the next start exits before READY, the one after works
                    eng.proc.kill()
                    eng.proc.wait(10)
                    with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
                        eng.restart()
                    self.assertFalse(fail.exists(), "the failing start never ran")
                    warnings = [x for x in out.getvalue().splitlines() if "did not start" in x]
                    self.assertEqual(warnings, ["[server] warning: the engine did not start (try 1 of 3): the engine exited "
                                                "(code 1) before it was ready; retrying in 0 s"])
                    self.assertTrue(eng.alive())
                    self.assertEqual(eng.max_context, 4096)
                    self.assertFalse(eng.starting)
                finally:
                    gate.touch()
                    eng.unload()

    def test_a_start_refused_for_its_settings_is_not_retried(self):
        """An engine that exits with SETTINGS_REFUSED_EXIT would refuse the same flags again: one start, no retry."""
        from unittest import mock
        from serve.engine.errors import EngineStartError
        with tempfile.TemporaryDirectory() as d:
            script, gate, refuse, starts = (Path(d) / n for n in ("fake_engine.py", "ready", "refuse", "starts"))
            script.write_text(FAKE_ENGINE_REFUSES, encoding="utf-8")
            real = subprocess.Popen
            with mock.patch.object(subprocess, "Popen",
                                   lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)), \
                 mock.patch.object(ProcessEngine, "RESTART_RETRY_S", 0.0):
                gate.touch()
                eng = ProcessEngine("basalt", ["--gate", str(gate), "--refuse", str(refuse), "--starts", str(starts)])
                try:
                    refuse.touch()                        # every start from here refuses its settings
                    eng.proc.kill()
                    eng.proc.wait(10)
                    with mock.patch("sys.stdout", new_callable=io.StringIO) as out, self.assertRaises(EngineStartError) as cm:
                        eng.restart(tries=3)
                    self.assertEqual(str(cm.exception), "the engine exited (code 78) before it was ready")
                    self.assertEqual(starts.read_text(), "xx", "the refused start was retried")   # the first start and one more
                    self.assertNotIn("did not start", out.getvalue())
                    self.assertFalse(eng.alive())
                finally:
                    gate.touch()
                    eng.unload()

    def test_failed_restart_keeps_the_known_context(self):
        """After a failed restart max_context is 0 but known_ctx applies, so the request reaches run()."""
        tok = ByteTokenizer()
        eng = MockEngine(tok, "</think>\n\nok", max_context=0)
        eng.known_ctx, eng.starting = 4096, False
        svc = Service(eng, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            req = urllib.request.Request(base + "/v1/chat/completions",
                                         data=json.dumps({"model": "basalt", "max_tokens": 16,
                                                          "messages": [{"role": "user", "content": "hi"}]}).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                self.assertEqual(r.status, 200)
        finally:
            httpd.shutdown()

    def test_context_zero_is_503(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "</think>\n\nok", max_context=0), tok,
                      ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            for path, body in (("/v1/chat/completions", {"model": "basalt", "messages": [{"role": "user", "content": "hi"}],
                                                         "max_tokens": 16}),
                               ("/v1/messages", {"model": "basalt", "max_tokens": 16,
                                                 "messages": [{"role": "user", "content": "hi"}]})):
                req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
                with self.assertRaises(urllib.error.HTTPError) as cm:
                    urllib.request.urlopen(req, timeout=30)
                with cm.exception as e:
                    self.assertEqual(e.code, 503, path)
                    text = e.read().decode()
                self.assertIn("starting", text)
                self.assertNotIn("leaves no room", text)
        finally:
            httpd.shutdown()
            httpd.server_close()


class SilentEngine(unittest.TestCase):
    """An engine silent for engine_silence_s (or ignoring STOP) is ended and the request fails with EngineDied."""

    def bare(self, silence, can_stop=False):
        import io
        import queue
        engine = ProcessEngine.__new__(ProcessEngine)
        engine.proc = mock.Mock()
        engine.proc.stdin = io.StringIO()
        engine.proc.poll.return_value = None
        engine.lines, engine.can_stop, engine.max_context = queue.Queue(), can_stop, 4096
        engine.silence_s, engine.log_path = silence, None
        return engine

    def later(self, engine, delay, *lines):
        def put():
            time.sleep(delay)
            for x in lines:
                engine.lines.put(x)
        threading.Thread(target=put, daemon=True).start()

    def test_slow_consumer_keeps_received_completion(self):
        for prefetched in (False, True):
            with self.subTest(prefetched=prefetched), mock.patch("time.monotonic", return_value=100.) as now:
                engine = self.bare(1.0, can_stop=True)
                engine.lines.put("T 5")
                done = "DONE 1 1 0 1 stop"
                if prefetched:
                    engine.lines.put(done)
                gen = engine.generate([1], 10, {}, threading.Event())
                self.assertEqual(next(gen), 5)
                if not prefetched:
                    engine.lines.put(done)
                now.return_value += 2
                self.assertEqual(list(gen), [])
                engine.proc.kill.assert_not_called()

    def test_silence_mid_answer_ends_the_engine(self):
        from serve.engine.errors import EngineSilent
        engine = self.bare(0.3)
        engine.lines.put("T 5")
        gen = engine.generate([1], 10, {}, threading.Event())
        self.assertEqual(next(gen), 5)
        t0 = time.monotonic()
        with self.assertRaises(EngineSilent) as cm:
            next(gen)
        self.assertIsInstance(cm.exception, EngineDied)          # every EngineDied path handles it
        self.assertLess(time.monotonic() - t0, 5)
        engine.proc.kill.assert_called_once()
        self.assertFalse(engine.alive())                          # the next request restarts it
        self.assertIn("lost step", engine.death_note())
        self.assertNotIn("STOP", engine.proc.stdin.getvalue())    # nothing is listening: no STOP, no drain

    def test_prompt_chunks_set_the_wait(self):
        # a PP line every second, at 100 tok/s: far over a 0.3 s silence, but each chunk is on time for its size
        engine = self.bare(0.3)
        engine.lines.put("RESUME 0")
        engine.lines.put("PP 100 300 1000 100.0")
        self.later(engine, 1.0, "PP 200 300 2000 100.0", "T 7", "DONE 1 300 2000 1 length")
        self.assertEqual(list(engine.generate([1], 10, {}, threading.Event())), [None, None, 7])
        engine.proc.kill.assert_not_called()

    def test_a_long_first_chunk_is_allowed(self):
        # 100 prompt tokens at the slowest prompt reading (50 tok/s): 2 s on top of the silence before the first PP
        engine = self.bare(0.3)
        self.later(engine, 1.0, "PP 100 100 1000 100.0", "DONE 0 100 1000 0 length")
        self.assertEqual(list(engine.generate([1] * 100, 10, {}, threading.Event())), [None])
        engine.proc.kill.assert_not_called()

    def test_a_stop_never_acknowledged(self):
        from serve.engine.errors import EngineSilent
        engine = self.bare(0.3, can_stop=True)
        engine.lines.put("T 5")
        gen = engine.generate([1], 10, {}, threading.Event())
        self.assertEqual(next(gen), 5)
        with self.assertRaises(EngineSilent):
            gen.close()                                           # the consumer stopped: STOP, then the drain
        self.assertIn("STOP", engine.proc.stdin.getvalue())
        engine.proc.kill.assert_called_once()
        self.assertFalse(engine.alive())

    def test_zero_waits_as_before(self):
        engine = self.bare(0)
        self.later(engine, 0.5, "T 5", "DONE 1 1 1 1 length")
        self.assertEqual(list(engine.generate([1], 10, {}, threading.Event())), [5])


FAKE_LOST_STEP = '''import pathlib, sys, time
mark = pathlib.Path(sys.argv[sys.argv.index("--mark") + 1])
mode = sys.argv[sys.argv.index("--mode") + 1]
print("READY 4096 stop", flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
    if line.startswith("GEN"):
        if not mark.exists():                    # the first engine loses step: it never says DONE
            mark.touch()
            print("T 104", flush=True)
            if mode == "stop":
                print("T 257", flush=True)       # <|im_end|>: the server STOPs and drains, and the engine is silent
            time.sleep(3600)
        print("T 111", flush=True)
        print("T 107", flush=True)
        print("DONE 2 5 1.0 1.0 length", flush=True)
'''


class LostStep(unittest.TestCase):
    """With a real process: a silent engine ends the request with an error and the next request restarts it."""

    def run_mode(self, mode, stream):
        with tempfile.TemporaryDirectory() as d:
            script, mark = Path(d) / "fake_engine.py", Path(d) / "lost"
            script.write_text(FAKE_LOST_STEP, encoding="utf-8")
            real = subprocess.Popen
            with mock.patch.object(subprocess, "Popen",
                                   lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
                eng = ProcessEngine("basalt", ["--mark", str(mark), "--mode", mode])
                eng.silence_s = 0.5
                tok = ByteTokenizer()
                svc = Service(eng, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
                httpd = serve(svc, port=0)
                base = f"http://127.0.0.1:{httpd.server_address[1]}"
                body = {"model": "basalt", "max_tokens": 2, "reasoning_effort": "none", "stream": stream,
                        "messages": [{"role": "user", "content": "hi"}]}
                try:
                    first = eng.proc
                    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                                 headers={"Content-Type": "application/json"})
                    try:
                        with urllib.request.urlopen(req, timeout=60) as r:
                            text = r.read().decode()
                    except urllib.error.HTTPError as e:
                        self.assertEqual(e.code, 503)
                        text = e.read().decode()
                    self.assertIn("the next request restarts it", text)
                    self.assertIsNotNone(first.poll(), "the silent engine still runs")
                    self.assertEqual(svc.history[-1]["finish"], "error")
                    with urllib.request.urlopen(req, timeout=60) as r:
                        text = r.read().decode()
                    self.assertIsNot(eng.proc, first)
                    if stream:
                        answer = "".join(json.loads(x[6:])["choices"][0]["delta"].get("content") or ""
                                         for x in text.splitlines() if x.startswith("data: {") and "choices" in x)
                    else:
                        answer = json.loads(text)["choices"][0]["message"]["content"]
                    self.assertEqual(answer, "ok")
                finally:
                    httpd.shutdown()
                    httpd.server_close()
                    eng.unload()

    def test_silent_mid_answer(self):
        self.run_mode("silent", stream=False)

    def test_silent_mid_stream(self):
        self.run_mode("silent", stream=True)

    def test_stop_never_acknowledged(self):
        self.run_mode("stop", stream=False)


class TemplateAndCollectEdgeCases(unittest.TestCase):
    def test_chat_template_leading_tool_message_opens_user_turn(self):
        tpl = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")
        single = tpl.render([{"role": "tool", "content": "r1"}], enable_thinking=False)
        self.assertIn("<|im_start|>user\n<tool_response>\nr1\n</tool_response><|im_end|>\n", single)
        self.assertEqual(single.count("<|im_start|>"), single.count("<|im_end|>") + 1)  # +1 for open assistant turn
        pair = tpl.render([{"role": "tool", "content": "r1"}, {"role": "tool", "content": "r2"}], enable_thinking=False)
        self.assertIn("<|im_start|>user\n<tool_response>\nr1\n</tool_response>\n<tool_response>\nr2\n</tool_response><|im_end|>\n", pair)

    def test_collect_handles_early_cancel_before_done(self):
        from serve.api.anthropic import anthropic_collect
        from serve.api.openai import openai_collect

        # OpenAI: empty stream, heartbeats only, or role chunk without usage/finish_reason
        for chunks in ([], [None], [{"id": "c1", "created": 1, "model": "m",
                                     "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hi"},
                                                  "finish_reason": None}]}]):
            out = openai_collect(chunks)
            self.assertEqual(out["choices"][0]["finish_reason"], "stop")
            self.assertIn("usage", out)

        # Anthropic: empty stream, heartbeats only, or stream cancelled mid-tool_use before stop/delta
        for events in ([], [None], [
            ("message_start", {"type": "message_start", "message": {
                "id": "msg_1", "type": "message", "role": "assistant", "model": "m", "content": [],
                "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 5, "output_tokens": 0}}}),
            ("content_block_start", {"type": "content_block_start", "index": 0,
                                     "content_block": {"type": "tool_use", "id": "t1", "name": "f", "input": {}}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                     "delta": {"type": "input_json_delta", "partial_json": '{"x":'}}),
        ]):
            msg = anthropic_collect(events)
            self.assertEqual(msg["stop_reason"], "end_turn")
            self.assertEqual(msg["content"], [])


class UrlHostFormatting(unittest.TestCase):
    def test_url_host_formats_ipv6_and_wildcards(self):
        from serve.server import url_host

        self.assertEqual(url_host("0.0.0.0"), "127.0.0.1")
        self.assertEqual(url_host(""), "127.0.0.1")
        self.assertEqual(url_host("::"), "127.0.0.1")
        self.assertEqual(url_host("::1"), "[::1]")
        self.assertEqual(url_host("[::1]"), "[::1]")
        self.assertEqual(url_host("fe80::1"), "[fe80::1]")
        self.assertEqual(url_host("127.0.0.1"), "127.0.0.1")
        self.assertEqual(url_host("localhost"), "localhost")


class DebugGapWords(unittest.TestCase):
    """--debug adds --gap-warnings to the engine words, once, and only when the engine knows the flag."""

    def test_the_flag_reaches_the_engine_words_once(self):
        from serve.server import debug_gap_words

        self.assertEqual(debug_gap_words(True, ["--gap-warnings", "--grammar"], []), ["--gap-warnings"])
        self.assertEqual(debug_gap_words(False, ["--gap-warnings"], []), [])
        self.assertEqual(debug_gap_words(True, ["--gap-warnings"], ["--gap-warnings", "10"]), [])
        self.assertEqual(debug_gap_words(True, ["--gap-warnings"], ["--gap-warnings=10"]), [])
        self.assertEqual(debug_gap_words(True, ["--grammar"], []), [])        # the engine does not know the flag
        self.assertEqual(debug_gap_words(True, None, []), [])                 # an engine we could not ask


class DebugTraceWords(unittest.TestCase):
    """--debug adds --trace-ring to the engine words, once, and only when the engine knows the flag."""

    def test_the_flag_reaches_the_engine_words_once(self):
        from serve.server import debug_trace_words

        self.assertEqual(debug_trace_words(True, ["--trace-ring", "--grammar"], []), ["--trace-ring"])
        self.assertEqual(debug_trace_words(False, ["--trace-ring"], []), [])
        self.assertEqual(debug_trace_words(True, ["--trace-ring"], ["--trace-ring", "5"]), [])
        self.assertEqual(debug_trace_words(True, ["--trace-ring"], ["--trace-ring=5"]), [])
        self.assertEqual(debug_trace_words(True, ["--grammar"], []), [])      # the engine does not know the flag
        self.assertEqual(debug_trace_words(True, None, []), [])               # an engine we could not ask


class MergeLines(unittest.TestCase):
    """merges.txt of a model file written on Windows has CRLF line ends; the tokenizer must still accept it."""

    def test_crlf_and_lf_read_the_same(self):
        from serve.server import merge_lines
        self.assertEqual(merge_lines(b"a b\r\nc d"), ["a b", "c d"])
        self.assertEqual(merge_lines(b"a b\nc d"), ["a b", "c d"])

    def test_the_tokenizer_accepts_a_crlf_merges_file(self):
        import tokenizer as ST
        from serve.server import merge_lines
        tokens = ["a", "b", "ab", "\u0120"]
        plain = ST.Tokenizer(tokens, merge_lines(b"a b"), [1] * len(tokens))
        crlf = ST.Tokenizer(tokens, merge_lines(b"a b\r\n\xc4\xa0 a"), [1] * len(tokens))
        self.assertEqual(plain.ranks, {("a", "b"): 0})
        self.assertEqual(crlf.ranks, {("a", "b"): 0, ("\u0120", "a"): 1})
