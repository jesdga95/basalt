"""Model discovery, on-demand loading and safe unloading over the actual HTTP API."""
import json
import io
import os
import subprocess
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve.engine.errors import EngineDied, EngineStartError, EngineStuck
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer


class ResidentEngine(ProcessEngine):
    takes_text = False      # its generate() is the mock engine's: ids only
    def __init__(self, tok):
        self.reply = MockEngine(tok, "Hello.", max_context=4096)
        self.max_context, self.info, self.last = 4096, {}, {}
        self.loaded, self.starts, self.closes = False, 0, 0
        self.unloaded = True
        self.progress = None

    def alive(self):
        return self.loaded

    def exit_code(self):
        return None

    def restart(self):
        self.loaded = True
        self.starts += 1
        self.unloaded = False

    def close(self):
        self.loaded = False
        self.closes += 1

    def unload(self):
        self.close()
        self.unloaded = True

    def generate(self, *args, **kwargs):
        yield from self.reply.generate(*args, **kwargs)


class Lifecycle(unittest.TestCase):
    def test_close_sends_eof_before_waiting_for_windows_reader(self):
        engine = ProcessEngine("missing-executable", [], lazy=True)
        proc = mock.Mock()
        proc.stdin, proc.stdout = io.StringIO(), io.StringIO()
        proc.poll.side_effect = [None, 0]
        proc.wait.side_effect = lambda **kwargs: self.assertTrue(proc.stdin.closed)
        engine.proc = proc
        engine.close()
        self.assertIsNone(engine.proc)
        proc.kill.assert_not_called()

    def test_close_does_not_forget_a_process_still_exiting(self):
        engine = ProcessEngine("missing-executable", [], lazy=True)
        proc = mock.Mock()
        proc.stdin, proc.stdout = io.StringIO(), io.StringIO()
        proc.poll.return_value = None
        proc.wait.side_effect = subprocess.TimeoutExpired("engine", 2)
        engine.proc = proc
        with self.assertRaisesRegex(EngineStuck, "still releasing"):
            engine.close()
        self.assertIs(engine.proc, proc)
        proc.terminate.assert_called_once()
        proc.kill.assert_called_once()

    def test_close_terminates_before_it_kills(self):
        # an engine that ignores QUIT is terminated first; kill is the last resort
        engine = ProcessEngine("missing-executable", [], lazy=True)
        proc = mock.Mock()
        proc.stdin, proc.stdout = io.StringIO(), io.StringIO()
        proc.poll.side_effect = [None, 0]
        proc.wait.side_effect = [subprocess.TimeoutExpired("engine", 20), 0]
        engine.proc = proc
        engine.close()
        proc.terminate.assert_called_once()
        proc.kill.assert_not_called()
        self.assertIsNone(engine.proc)

    def test_close_raises_engine_stuck_when_terminate_and_kill_raise_permission_error(self):
        # Windows raises PermissionError (WinError 5) when terminating a child stuck in ExitProcess;
        # close() must still wait, escalate to kill, and raise EngineStuck rather than silently returning.
        engine = ProcessEngine("missing-executable", [], lazy=True)
        proc = mock.Mock()
        proc.stdin, proc.stdout = io.StringIO(), io.StringIO()
        proc.poll.return_value = None
        proc.terminate.side_effect = PermissionError(13, "Access is denied")
        proc.kill.side_effect = PermissionError(13, "Access is denied")
        proc.wait.side_effect = subprocess.TimeoutExpired("engine", 20)
        engine.proc = proc
        with self.assertRaisesRegex(EngineStuck, "still releasing"):
            engine.close()
        self.assertIs(engine.proc, proc)
        proc.terminate.assert_called_once()
        proc.kill.assert_called_once()

    def test_close_handles_permission_error_when_child_already_exited(self):
        # Benign exit race: terminate() raises PermissionError because the child exited concurrently,
        # then wait() completes immediately and poll() reports the exit code.
        engine = ProcessEngine("missing-executable", [], lazy=True)
        proc = mock.Mock()
        proc.stdin, proc.stdout = io.StringIO(), io.StringIO()
        proc.poll.side_effect = [None, 0]
        proc.terminate.side_effect = PermissionError(13, "Access is denied")
        proc.wait.side_effect = [subprocess.TimeoutExpired("engine", 20), 0]
        engine.proc = proc
        engine.close()
        proc.terminate.assert_called_once()
        proc.kill.assert_not_called()
        self.assertIsNone(engine.proc)

    def test_pin_retry_requires_confirmed_exit(self):
        from serve.engine import pin_calibration as pins

        for exit_code in (None, 1):
            with self.subTest(exit_code=exit_code):
                engine = ProcessEngine("missing-executable", [], lazy=True)
                engine.calibrate_pins = True
                first, second = mock.Mock(), mock.Mock()
                first.wait.side_effect = subprocess.TimeoutExpired("engine", 5)
                first.poll.return_value = exit_code
                children = iter((first, second))

                def launch(*args):
                    engine.proc = next(children)

                with (mock.patch.object(pins, "identity", return_value=None),
                      mock.patch.object(pins, "measure", return_value=pins.GIB) as measure,
                      mock.patch.object(engine, "_launch", side_effect=launch) as start,
                      mock.patch.object(engine, "_wait_ready", side_effect=["out of memory", None]),
                      mock.patch.object(engine, "_activate")):
                    if exit_code is None:
                        with self.assertRaisesRegex(EngineStuck, "still releasing"):
                            engine.restart()
                        measure.assert_called_once()
                        start.assert_called_once()
                        self.assertIs(engine.proc, first)
                    else:
                        # The child exited between the timeout and the final poll.
                        engine.restart()
                        self.assertEqual(measure.call_count, 2)
                        self.assertEqual(start.call_count, 2)
                        self.assertIs(engine.proc, second)
                    first.kill.assert_called_once()
                    first.wait.assert_called_once_with(timeout=5)

    def test_restart_refuses_duplicate_spawn_when_close_raises_engine_stuck(self):
        engine = ProcessEngine("missing-executable", [], lazy=True)
        proc = mock.Mock()
        proc.stdin, proc.stdout = io.StringIO(), io.StringIO()
        proc.poll.return_value = None
        proc.terminate.side_effect = PermissionError(13, "Access is denied")
        proc.kill.side_effect = PermissionError(13, "Access is denied")
        proc.wait.side_effect = subprocess.TimeoutExpired("engine", 20)
        engine.proc = proc
        with mock.patch("serve.engine.lifeline.popen") as popen_mock:
            with self.assertRaisesRegex(EngineStuck, "still releasing"):
                engine.restart(tries=2)
            popen_mock.assert_not_called()
        self.assertFalse(engine.loading)
        self.assertFalse(engine.starting)
        self.assertIs(engine.proc, proc)

    def test_close_escalates_to_kill_on_post_terminate_oserror_and_handles_already_exited(self):
        engine = ProcessEngine("missing-executable", [], lazy=True)
        proc = mock.Mock()
        proc.stdin, proc.stdout = io.StringIO(), io.StringIO()
        proc.poll.side_effect = [None, 0]
        proc.wait.side_effect = [
            subprocess.TimeoutExpired("engine", 20),
            OSError("wait interrupted"),
            OSError("child already reaped"),
        ]
        engine.proc = proc
        engine.close()
        proc.terminate.assert_called_once()
        proc.kill.assert_called_once()
        self.assertIsNone(engine.proc)

    def test_start_timeout_skips_closing_streams_held_by_stuck_pump_threads(self):
        # On Windows/CPython, calling stream.close() while a reader thread is still blocked in
        # ReadFile() deadlocks on BufferedReader's internal lock and leaves loading=True forever.
        real_open = open
        for mode in ("sink", "stamped_log"):
            with self.subTest(mode=mode):
                release = threading.Event()
                stdout_reading = threading.Event()
                stderr_reading = threading.Event()
                stdout_done = threading.Event()
                stderr_done = threading.Event()

                class StuckPipe:
                    def __init__(self, reading_ev, done_ev, rel_ev):
                        self._reading_ev = reading_ev
                        self._done_ev = done_ev
                        self._rel_ev = rel_ev
                        self.close_called = False

                    def __iter__(self):
                        self._reading_ev.set()
                        self._rel_ev.wait(timeout=10)
                        self._done_ev.set()
                        return iter(())

                    def close(self):
                        self.close_called = True
                        if not self._rel_ev.is_set():
                            raise AssertionError("close() called while reader thread still blocked")

                class GuardedLog:
                    def __init__(self, rel_ev):
                        self._rel_ev = rel_ev
                        self.close_called = False

                    def write(self, _s):
                        return 0

                    def flush(self):
                        pass

                    def close(self):
                        self.close_called = True
                        if not self._rel_ev.is_set():
                            raise AssertionError("log.close() called while reader thread still alive")

                proc = mock.Mock()
                proc.stdin = io.StringIO()
                proc.stdout = StuckPipe(stdout_reading, stdout_done, release)
                proc.stderr = StuckPipe(stderr_reading, stderr_done, release)
                proc.kill.side_effect = PermissionError(13, "Access is denied")
                proc.wait.side_effect = subprocess.TimeoutExpired("engine", 5)

                fake_log = GuardedLog(release)
                try:
                    with tempfile.TemporaryDirectory() as td:
                        log_path = str(Path(td) / "engine.log") if mode == "stamped_log" else None
                        if log_path:
                            Path(log_path).write_text("", encoding="utf-8")
                        sink_val = (lambda _line: None) if mode == "sink" else None

                        def fake_open(path, fmode="r", *a, **kw):
                            if log_path and str(path) == log_path and "a" in fmode:
                                return fake_log
                            return real_open(path, fmode, *a, **kw)

                        with (
                            mock.patch.object(ProcessEngine, "stderr_sink", sink_val),
                            mock.patch("serve.engine.lifeline.popen", return_value=proc),
                            mock.patch("serve.engine.process.frame_pipes", lambda *a, **k: None),
                            mock.patch("serve.engine.process.ENGINE_READY_S", 0.05),
                            mock.patch("serve.engine.process.narrate_start", lambda *a, **k: None),
                            mock.patch("serve.engine.process.open", side_effect=fake_open, create=True),
                        ):
                            t0 = time.monotonic()
                            with self.assertRaisesRegex(EngineStartError, "did not report READY"):
                                ProcessEngine("fake-engine", [], log=log_path)
                            elapsed = time.monotonic() - t0
                    self.assertTrue(stdout_reading.is_set())
                    self.assertTrue(stderr_reading.is_set())
                    self.assertLess(elapsed, 8.0)
                    self.assertTrue(proc.stdin.closed)
                    self.assertFalse(proc.stdout.close_called)
                    self.assertFalse(proc.stderr.close_called)
                    if mode == "stamped_log":
                        self.assertFalse(fake_log.close_called)
                finally:
                    release.set()
                    stdout_done.wait(timeout=2)
                    stderr_done.wait(timeout=2)

    def test_close_skips_closing_streams_held_by_stuck_pump_threads(self):
        release = threading.Event()
        stdout_started = threading.Event()
        stderr_started = threading.Event()

        def hold(ev):
            ev.set()
            release.wait(timeout=10)

        engine = ProcessEngine("missing-executable", [], lazy=True)
        proc = mock.Mock()
        proc.stdin = io.StringIO()
        proc.stdout = mock.Mock()
        proc.stderr = mock.Mock()
        proc.poll.side_effect = [None, 0]
        fake_log = mock.Mock()
        engine.proc = proc
        engine.log = fake_log
        engine.pump = threading.Thread(target=hold, args=(stdout_started,), daemon=True)
        engine.err_pump = threading.Thread(target=hold, args=(stderr_started,), daemon=True)
        engine.pump.start()
        engine.err_pump.start()
        stdout_started.wait(timeout=2)
        stderr_started.wait(timeout=2)
        try:
            engine.close()
            self.assertIsNone(engine.proc)
            self.assertTrue(proc.stdin.closed)
            proc.stdout.close.assert_not_called()
            proc.stderr.close.assert_not_called()
            fake_log.close.assert_not_called()
        finally:
            release.set()
            engine.pump.join(timeout=2)
            engine.err_pump.join(timeout=2)

    def test_restart_stuck_ready_pump_clears_loading_and_preserves_pump_for_later_close(self):
        # End-to-end handoff: restart() -> __init__() timeout on stuck zombie -> EngineStuck ->
        # loading=False -> later close() after child finally exits must still see ready_pump via self.pump.
        release = threading.Event()
        stdout_reading = threading.Event()
        stdout_done = threading.Event()

        class StuckStdout:
            def __init__(self):
                self.close_called = False

            def __iter__(self):
                stdout_reading.set()
                release.wait(timeout=10)
                stdout_done.set()
                return iter(())

            def close(self):
                self.close_called = True
                if not release.is_set():
                    raise AssertionError("stdout.close() called while ready_pump still blocked")

        proc = mock.Mock()
        proc.stdin = io.StringIO()
        proc.stdout = StuckStdout()
        proc.stderr = None
        proc.kill.side_effect = PermissionError(13, "Access is denied")
        proc.wait.side_effect = subprocess.TimeoutExpired("engine", 5)
        proc.poll.return_value = None

        engine = ProcessEngine("fake-engine", [], lazy=True)
        try:
            with (
                mock.patch.object(ProcessEngine, "stderr_sink", None),
                mock.patch("serve.engine.lifeline.popen", return_value=proc),
                mock.patch("serve.engine.process.frame_pipes", lambda *a, **k: None),
                mock.patch("serve.engine.process.ENGINE_READY_S", 0.05),
                mock.patch("serve.engine.process.narrate_start", lambda *a, **k: None),
            ):
                with self.assertRaises(EngineStuck):
                    engine.restart(tries=2)
            self.assertFalse(engine.loading)
            self.assertFalse(engine.starting)
            self.assertIsNotNone(engine.pump)
            self.assertTrue(engine.pump.is_alive())
            self.assertTrue(stdout_reading.is_set())
            self.assertFalse(proc.stdout.close_called)

            # Once the zombie finally exits, close() must join self.pump (ready_pump) and still skip stdout.close()
            proc.poll.side_effect = [None, 0]
            proc.wait.side_effect = None
            proc.wait.return_value = 0
            engine.close()
            self.assertIsNone(engine.proc)
            self.assertFalse(proc.stdout.close_called)
        finally:
            release.set()
            stdout_done.wait(timeout=2)

    def test_post_load_returns_503_json_when_restart_raises_engine_stuck(self):
        def stuck():
            raise EngineStuck("the engine is still releasing GPU/RAM")
        self.engine.restart = stuck
        code, body = self.request("/load", {})
        self.assertEqual(code, 503)
        self.assertIn("still releasing", body["error"]["message"])

    def test_native_lazy_constructor_does_not_start_a_process(self):
        engine = ProcessEngine("missing-executable", ["--max-context", "16384"], lazy=True)
        self.assertFalse(engine.alive())
        self.assertEqual(engine.max_context, 16384)
        self.assertIsNone(engine.exit_code())
        engine.close()

    def setUp(self):
        tok = ByteTokenizer()
        self.engine = ResidentEngine(tok)
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def request(self, path, body=None, headers=None):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            response = urllib.request.urlopen(req, timeout=10)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            data = response.read().decode()
            return response.status, data if "event-stream" in response.headers.get("Content-Type", "") else json.loads(data)

    def test_discover_chat_unload_and_stream_reload(self):
        self.assertEqual(self.request("/api/health")[1]["service"], "basalt")
        self.assertFalse(self.request("/v1/status")[1]["loaded"])
        self.assertEqual(self.request("/v1/models")[1]["data"][0]["status"]["value"], "unloaded")
        self.assertTrue(self.request("/props")[1]["models_autoload"])
        self.assertEqual(self.engine.starts, 0)
        chat = {"model": "basalt", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 32, "reasoning_effort": "none"}
        for _ in range(2):
            code, answer = self.request("/v1/chat/completions", chat)
            self.assertEqual(code, 200)
            self.assertEqual(answer["choices"][0]["message"]["content"], "Hello.")
        self.assertEqual(self.engine.starts, 1)
        self.assertFalse(self.request("/v1/unload", {})[1]["loaded"])
        code, stream = self.request("/v1/chat/completions", {**chat, "stream": True})
        self.assertEqual(code, 200)
        self.assertIn("data: [DONE]", stream)
        self.assertEqual(self.engine.starts, 2)

    def test_a_missing_engine_binary_is_a_503_with_the_reason(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "engine.log"
            engine = ProcessEngine(str(Path(d) / "no-such-engine"), [], log=str(log), lazy=True)
            self.svc.engine = engine
            chat = {"model": "basalt", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 32, "reasoning_effort": "none"}
            with mock.patch("serve.engine.process.narrate_start", lambda *a, **k: None):
                for stream in (False, True):
                    with self.subTest(stream=stream):
                        code, body = self.request("/v1/chat/completions", {**chat, "stream": stream})
                        self.assertEqual(code, 503, body)
                        self.assertIn("the engine could not be started", body["error"]["message"])
                        self.assertIn("no-such-engine", body["error"]["message"])
                        self.assertIsNone(engine.proc)
                        self.assertFalse(engine.starting)

    def test_start_oserror_without_filename_includes_engine_path(self):
        # On Windows, CreateProcess raises OSError subclasses with filename=None; the 503 reason
        # must name the executable (or missing cwd) without altering POSIX errors that already carry filename.
        chat = {"model": "basalt", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 32, "reasoning_effort": "none"}
        with tempfile.TemporaryDirectory() as d:
            existing_bin = Path(d) / "existing-basalt.exe"
            existing_bin.write_bytes(b"")
            path_dir = Path(d) / "bin"
            path_dir.mkdir()
            bare_bin = path_dir / ("custom-basalt.exe" if os.name == "nt" else "custom-basalt")
            bare_bin.write_bytes(b"")
            if os.name != "nt":
                os.chmod(bare_bin, 0o700)
            missing_cwd = str(Path(d) / "no-such-cwd")
            cases = [
                ("missing_bin", str(Path(d) / "missing-basalt.exe"), None, None,
                 FileNotFoundError(2, "The system cannot find the file specified"), ["missing-basalt.exe"], []),
                ("substring_bin", "file", None, None,
                 FileNotFoundError(2, "The system cannot find the file specified"), [": 'file'"], []),
                ("missing_cwd", str(existing_bin), missing_cwd, None,
                 NotADirectoryError(20, "The directory name is invalid"), ["no-such-cwd"], ["existing-basalt.exe"]),
                ("dir_bin_with_missing_cwd", d, missing_cwd, None,
                 PermissionError(13, "Access is denied"), [repr(d)], ["no-such-cwd"]),
                ("custom_env_path_missing_cwd", bare_bin.name, missing_cwd, {"PATH": str(path_dir)},
                 NotADirectoryError(20, "The directory name is invalid"), ["no-such-cwd"], [bare_bin.name]),
                ("custom_env_empty_path", bare_bin.name, missing_cwd, {"PATH": ""},
                 FileNotFoundError(2, "The system cannot find the file specified"), [bare_bin.name], ["no-such-cwd"]),
                ("posix_filename_kept", str(Path(d) / "ignored-bin"), None, None,
                 FileNotFoundError(2, "No such file or directory", "/custom/posix-bin"), ["/custom/posix-bin"], ["ignored-bin"]),
                ("empty_filename_kept", str(Path(d) / "ignored-empty"), None, None,
                 FileNotFoundError(2, "No such file or directory", ""), [": ''"], ["ignored-empty"]),
                ("nul_byte_bin", "bad\x00bin", missing_cwd, None,
                 OSError(22, "Invalid argument"), ["bad\\x00bin"], ["no-such-cwd"]),
            ]
            for name, bin_path, cwd, env, err, must_have, must_not in cases:
                with self.subTest(case=name):
                    engine = ProcessEngine(bin_path, [], cwd=cwd, env=env, log=str(Path(d) / f"{name}.log"), lazy=True)
                    self.svc.engine = engine
                    with (
                        mock.patch("serve.engine.lifeline.popen", side_effect=err),
                        mock.patch("serve.engine.process.narrate_start", lambda *a, **k: None),
                    ):
                        code, body = self.request("/v1/chat/completions", chat)
                    msg = body["error"]["message"]
                    self.assertEqual(code, 503, body)
                    for piece in must_have:
                        self.assertIn(piece, msg)
                    for piece in must_not:
                        self.assertNotIn(piece, msg)
                    self.assertIsNone(engine.proc)
                    self.assertFalse(engine.starting)

    def test_busy_auth_and_foreign_origin_cannot_unload(self):
        self.engine.loaded = True
        with self.svc.fifo:
            self.assertEqual(self.request("/v1/unload", {})[0], 409)
        self.svc.api_key = "local-secret"
        self.assertEqual(self.request("/v1/unload", {})[0], 401)
        self.assertEqual(self.request("/v1/unload", {}, {"Authorization": "Bearer local-secret",
                                                        "Origin": "https://other.example"})[0], 403)
        self.assertEqual(self.engine.closes, 0)
        self.assertTrue(self.engine.loaded)
        self.assertEqual(self.request("/v1/unload", {}, {"Authorization": "Bearer local-secret"})[0], 200)

    def test_an_engine_that_died_on_load_is_reported_as_such(self):
        # EngineDied is a RuntimeError: it keeps its own answer ("the next request restarts it")
        def died():
            raise EngineDied("the engine ended while it started")
        self.engine.restart = died
        code, body = self.request("/v1/chat/completions", {"model": "basalt", "messages": [{"role": "user", "content": "Hello"}]})
        self.assertEqual(code, 503)
        self.assertIn("the next request restarts it", body["error"]["message"])

    def test_idle_timeout_starts_after_load_completes(self):
        idle_timeout = 8.0
        tick = 0.125
        template = ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja")
        for duration in (0.0, tick, idle_timeout, 2 * idle_timeout):
            with self.subTest(load_duration=duration):
                tok = ByteTokenizer()
                engine = ResidentEngine(tok)
                svc = Service(engine, tok, template)
                restart = engine.restart

                with mock.patch.object(time, "time", return_value=100.0) as clock:
                    def timed_restart():
                        restart()
                        clock.return_value += duration

                    engine.restart = timed_restart
                    svc.load()
                    ready = clock.return_value
                    self.assertEqual(svc.unload(idle_for=idle_timeout), "busy")
                    clock.return_value = ready + idle_timeout - tick
                    self.assertEqual(svc.unload(idle_for=idle_timeout), "busy")
                    clock.return_value = ready + idle_timeout
                    self.assertEqual(svc.unload(idle_for=idle_timeout), "unloaded")

    def test_explicit_load_and_model_matching(self):
        self.assertEqual(self.request("/v1/load", {"model": "other-model"})[0], 404)
        self.assertEqual(self.engine.starts, 0)
        before = time.time()
        code, status = self.request("/v1/load", {"model": self.svc.model})
        self.assertEqual(code, 200)
        self.assertTrue(status["loaded"])
        self.assertEqual(self.engine.starts, 1)
        self.assertGreaterEqual(self.svc.last_request_at, before)
        self.svc.status["queued"] = 1
        self.assertEqual(self.request("/v1/load", {})[0], 409)
        self.assertEqual(self.request("/v1/unload", {})[0], 409)
        self.assertEqual(self.engine.closes, 0)
        self.assertEqual(self.request("/v1/load", {}, {"Content-Type": "text/plain"})[0], 415)


    def test_llama_protocol_load_and_unload_match_the_v1_routes(self):
        # pi's /llama extension calls POST /models/load and /models/unload; they must behave
        # exactly like /v1/load and /v1/unload
        self.assertEqual(self.request("/models/load", {"model": "other-model"})[0], 404)
        self.assertEqual(self.engine.starts, 0)
        before = time.time()
        code, status = self.request("/models/load", {"model": self.svc.model})
        self.assertEqual(code, 200)
        self.assertTrue(status["loaded"])
        self.assertGreaterEqual(self.svc.last_request_at, before)
        code, status = self.request("/models/unload", {"model": self.svc.model})
        self.assertEqual(code, 200)
        self.assertFalse(status["loaded"])
        self.assertEqual(self.request("/models/load", {}, {"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.request("/models/load", {}, {"Origin": "https://other.example"})[0], 403)
        self.assertEqual(self.engine.closes, 1)


if __name__ == "__main__":
    unittest.main()
