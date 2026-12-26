"""Idle sleep: the engine sleeps between requests (its VRAM released, its process kept) and the next request wakes it."""
import contextlib
import io
import json
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve.engine.errors import EngineDied, WakeBlocked
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service_core import RamShort
from serve.service import Service
from serve.service_sleep import available_ram_mib
from serve.util.text import ByteTokenizer


class Restore(unittest.TestCase):
    def test_missing_device_on_restore(self):
        from serve.engine import suspend
        with mock.patch.object(suspend, "_driver") as driver:
            driver.return_value.cuCheckpointProcessRestore.return_value = 100
            self.assertIn("no CUDA device", suspend.resume(42))
            driver.return_value.cuCheckpointProcessUnlock.assert_not_called()


class FreeRam(unittest.TestCase):
    def read(self, files):
        def fake_open(path, *_args, **_kw):
            if path not in files:
                raise FileNotFoundError(path)
            return io.StringIO(files[path])
        with mock.patch("builtins.open", fake_open):
            return available_ram_mib()

    def test_what_the_zfs_cache_gives_back_counts_as_free(self):
        from serve import service_sleep

        def arc(size, data, meta):
            rows = {"size": size, "c_min": 4096, "mru_evictable_data": data, "mru_evictable_metadata": meta,
                    "mfu_evictable_data": 0, "mfu_evictable_metadata": 0}
            return "13 1 0x01 6 1632 1 2\nname type data\n" + "".join(f"{k} 4 {v << 20}\n" for k, v in rows.items())
        mem = {"/proc/meminfo": "MemTotal: 134217728 kB\nMemAvailable: 20971520 kB\n"}
        stats = "/proc/spl/kstat/zfs/arcstats"
        self.assertEqual(self.read(mem), 20480)
        self.assertEqual(self.read({**mem, stats: arc(26624, 12288, 2048)}), 20480 + 14336)
        self.assertEqual(self.read({**mem, stats: arc(16384, 13312, 1024)}), 20480 + 12288)    # down to its minimum size
        self.assertEqual(self.read({**mem, stats: "name type data\nsize 4 1\n"}), 20480)
        with mock.patch.object(service_sleep, "_windows_available_ram_mib", return_value=None):
            self.assertIsNone(self.read({stats: arc(26624, 12288, 2048)}))

    def test_windows_fallback_reads_global_memory_status(self):
        import ctypes
        from serve import service_sleep

        def fake_status(ptr):
            ptr._obj.ullAvailPhys = 78 * (1 << 30)
            return 1

        fake_windll = SimpleNamespace(kernel32=SimpleNamespace(GlobalMemoryStatusEx=fake_status))
        with mock.patch.object(service_sleep.os, "name", "nt"), \
                mock.patch.object(ctypes, "windll", fake_windll, create=True):
            self.assertEqual(self.read({}), 78 * 1024)


class SleepyEngine(ProcessEngine):
    takes_text = False      # its generate() is the mock engine's: ids only

    def __init__(self, tok):
        self.reply = MockEngine(tok, "Hello.", max_context=4096)
        self.max_context, self.info, self.last = 4096, {}, {}
        self.asleep, self.unloaded, self.progress, self.restore_s = False, False, None, 0.0
        self.sleeps, self.wakes, self.closes = 0, 0, 0
        self.parked = None

    def alive(self):
        return True

    def can_sleep(self):
        return True

    def sleep(self, ram_check=None, timeout=120.0):
        why = ram_check() if ram_check is not None else None
        if why is not None:
            raise why if isinstance(why, ValueError) else ValueError(why)     # as engine/process.py: a RamShort keeps its numbers
        self.asleep = True
        self.sleeps += 1
        return {}

    def wake(self, timeout=120.0, vram_check=None):
        why = vram_check(self.parked) if vram_check is not None else None
        if why is not None:
            raise WakeBlocked(why)
        self.asleep = False
        self.wakes += 1
        return {}

    def unload(self):
        self.closes += 1
        self.unloaded = True

    def generate(self, *args, **kwargs):
        if self.asleep:
            raise AssertionError("a request reached a sleeping engine")
        yield from self.reply.generate(*args, **kwargs)


class IdleSleep(unittest.TestCase):
    def test_idle_ram_refusal_leaves_the_unload_deadline_intact(self):
        self.svc.idle_unload_s = 600
        self.svc.last_request_at = time.time() - 330
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            result = self.svc.sleep(idle_for=300, fits=lambda: "not enough RAM")
        self.assertEqual(result, "no ram")
        self.assertIn("600 s of inactivity", said.getvalue())
        self.assertEqual(self.svc.unload(idle_for=600), "busy")
        self.svc.last_request_at -= 300
        self.assertEqual(self.svc.unload(idle_for=600), "unloaded")
        self.assertTrue(self.engine.unloaded)

    def setUp(self):
        tok = ByteTokenizer()
        self.engine = SleepyEngine(tok)
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def chat(self):
        body = {"model": self.svc.model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read().decode())

    def test_sleeps_when_idle_and_the_next_request_wakes_it(self):
        self.assertIn(self.chat()["choices"][0]["finish_reason"], ("stop", "length"))
        self.assertEqual(self.svc.sleep(idle_for=3600), "busy")          # a request just now: not idle yet
        with mock.patch.object(self.svc, "_sleep_fits", return_value=None):
            self.assertEqual(self.svc.sleep(), "asleep")
            self.assertEqual(self.svc.sleep(), "asleep")                 # once
        self.assertEqual((self.engine.sleeps, self.engine.wakes), (1, 0))
        self.assertTrue(self.svc.v1_status()["asleep"])
        self.assertEqual(self.svc.metrics()["live"]["state"], "asleep")
        self.assertIn(self.chat()["choices"][0]["finish_reason"], ("stop", "length"))
        self.assertEqual((self.engine.sleeps, self.engine.wakes), (1, 1))
        self.assertFalse(self.engine.asleep)

    def test_stays_awake_when_the_gpu_state_would_not_fit_in_ram(self):
        with mock.patch.object(self.svc, "used_vram_mib", return_value=40000), \
                mock.patch("serve.service_sleep.available_ram_mib", return_value=44000):
            self.assertEqual(self.svc.sleep(), "no ram")
        self.assertEqual(self.engine.sleeps, 0)
        self.assertFalse(self.engine.asleep)

    def test_a_wake_into_a_card_someone_else_filled_names_the_holder_and_leaves_it_asleep(self):
        self.engine.parked = {0: 30000}
        with mock.patch.object(self.svc, "_sleep_fits", return_value=None):
            self.assertEqual(self.svc.sleep(), "asleep")
        self.svc.min_free_vram_wait_s = 0.1                # the wait is short here: the memory never comes back
        with mock.patch("serve.service_load.vram.free_mib", return_value=1000), \
                mock.patch("serve.service_load.vram.holders", return_value="pid 7 (some-program) 25.0 GiB on GPU 0"):
            body = {"model": self.svc.model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}
            req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(req, timeout=10)
            text = caught.exception.read().decode()
        self.assertEqual(caught.exception.code, 503)
        self.assertIn("pid 7 (some-program)", text)
        self.assertIn("GPU 0 needs 30000 MiB and has 1000 MiB free", text)
        self.assertEqual(self.engine.wakes, 0)                           # nothing was restored into a full card
        self.assertTrue(self.engine.asleep)                              # and it wakes once the memory is free
        with mock.patch("serve.service_load.vram.free_mib", return_value=40000):
            self.assertIn(self.chat()["choices"][0]["finish_reason"], ("stop", "length"))
        self.assertEqual(self.engine.wakes, 1)

    def test_the_wake_check_is_per_card(self):
        self.svc.min_free_vram_wait_s = 0.1                # the wait is short here: the memory never comes back
        free = {0: 1000, 1: 60000}                                       # a idle second card must not hide a full main one
        with mock.patch("serve.service_load.vram.free_mib", side_effect=lambda g: free[g]), \
                mock.patch("serve.service_load.vram.holders", return_value="pid 9 (x) 28.0 GiB on GPU 0"):
            why = self.svc._wake_vram_check({0: 30000, 1: 5000})
            self.assertIn("GPU 0 needs 30000 MiB and has 1000 MiB free", why)
            self.assertNotIn("GPU 1", why)
            free[0] = 31000
            self.assertIsNone(self.svc._wake_vram_check({0: 30000, 1: 5000}))
            self.assertIsNone(self.svc._wake_vram_check(None))           # nothing known: nothing refused

    def test_an_unlimited_wake_wait_ends_at_the_shutdown(self):
        self.engine.parked = {0: 30000}
        with mock.patch.object(self.svc, "_sleep_fits", return_value=None):
            self.assertEqual(self.svc.sleep(), "asleep")
        self.svc.min_free_vram_wait_s = 0                                # no ceiling: only a shutdown ends the wait
        self.svc.stop()
        with mock.patch("serve.service_load.vram.free_mib", return_value=1000):   # a card that could not take it back
            with self.assertRaises(EngineDied):                          # the shutdown, not the shortage message
                self.svc._wake_vram_check({0: 30000})
            with self.assertRaises(EngineDied):                          # and the failed wake does not swallow it
                self.svc._wake()
        self.assertEqual(self.engine.wakes, 0)                           # nothing was restored into a full card
        self.assertTrue(self.engine.asleep)

    def test_an_unlisted_engine_falls_back_to_the_cards_used_memory(self):
        self.engine.proc = SimpleNamespace(pid=4242)
        with mock.patch("serve.service_load.vram.process_mib", return_value=None), \
                mock.patch.object(self.svc, "used_vram_mib", return_value=40000), \
                mock.patch("serve.service_sleep.available_ram_mib", return_value=44000):
            self.assertEqual(self.svc.sleep(), "no ram")                 # NVML cannot see the pid: not taken for 0 MiB
        self.assertEqual(self.engine.sleeps, 0)

    def test_the_ram_check_counts_the_engines_own_memory(self):
        self.engine.proc = SimpleNamespace(pid=4242)
        with mock.patch("serve.service_load.vram.process_mib", return_value=20000) as own, \
                mock.patch.object(self.svc, "used_vram_mib", return_value=90000), \
                mock.patch("serve.service_sleep.available_ram_mib", return_value=30000):
            self.assertEqual(self.svc.sleep(), "asleep")                 # another program's 70000 MiB are not the engine's
        own.assert_called_with(4242)

    def test_unload_does_not_wake_it(self):
        with mock.patch.object(self.svc, "_sleep_fits", return_value=None):
            self.assertEqual(self.svc.sleep(), "asleep")
        self.svc.min_free_vram_wait_s = 0.1                # the wait is short here: the memory never comes back
        with mock.patch("serve.service_load.vram.free_mib", return_value=1000):   # a card that could not take a wake
            self.assertEqual(self.svc.unload(), "unloaded")
        self.assertEqual((self.engine.wakes, self.engine.closes), (0, 1))   # close() resumes or kills it itself

    def test_no_sleep_once_the_server_is_stopping(self):
        self.svc.stop()
        with mock.patch.object(self.svc, "_sleep_fits", return_value=None):
            self.assertEqual(self.svc.sleep(), "busy")
        self.assertEqual(self.engine.sleeps, 0)

    def test_unsupported_without_the_driver(self):
        with mock.patch.object(self.engine, "can_sleep", return_value=False):
            self.assertEqual(self.svc.sleep(), "unsupported")

    def test_a_failed_wake_loads_the_model_again_at_once_and_says_so_in_one_line(self):
        self.assertIn(self.chat()["choices"][0]["finish_reason"], ("stop", "length"))
        with mock.patch.object(self.svc, "_sleep_fits", return_value=None):
            self.assertEqual(self.svc.sleep(), "asleep")
        engine, up, starts = self.engine, [True], []
        engine.known_ctx, engine.log_path = 4096, "/tmp/engine.log"    # an engine that ran: a restart is announced

        def failed_wake(timeout=120.0, vram_check=None):
            engine.asleep, up[0] = False, False                          # ended, as ProcessEngine.wake leaves it
            raise EngineDied("VRAM: unspecified launch failure")

        def restart(tries=3):
            starts.append(tries)
            up[0] = True

        said = io.StringIO()
        with mock.patch.object(engine, "wake", side_effect=failed_wake), \
                mock.patch.object(engine, "alive", side_effect=lambda: up[0]), \
                mock.patch.object(engine, "restart", side_effect=restart, create=True), \
                mock.patch.object(engine, "death_note", return_value="waking the model failed (VRAM: unspecified "
                                  "launch failure)"), contextlib.redirect_stdout(said):
            self.assertIn(self.chat()["choices"][0]["finish_reason"], ("stop", "length"))   # the same request is served
        self.assertEqual(len(starts), 1)
        warnings = [line for line in said.getvalue().splitlines() if "warning" in line]
        self.assertEqual(warnings, ["[server] warning: waking the model failed (VRAM: unspecified launch failure); "
                                    "loading it again now, log /tmp/engine.log"])


class FailedWake(unittest.TestCase):
    """A WAKE the engine refuses ends it with the wake as its death note, not a silence."""

    def test_the_death_note_names_the_wake(self):
        engine = ProcessEngine.__new__(ProcessEngine)
        engine.proc, engine.sleep_lock, engine.asleep, engine.parked = mock.Mock(), threading.RLock(), True, None
        engine.proc.poll.return_value = None
        with mock.patch("serve.engine.process.suspend.resume", return_value=None), \
                mock.patch.object(engine, "_vram_command", side_effect=ValueError("VRAM: unspecified launch failure")):
            with self.assertRaises(EngineDied):
                engine.wake()
        engine.proc.kill.assert_called_once()
        self.assertFalse(engine.asleep)
        self.assertFalse(engine.alive())                                 # the load that follows starts it again
        self.assertEqual(engine.death_note(), "waking the model failed (VRAM: unspecified launch failure)")

    def test_a_restore_the_driver_refuses_is_named_too(self):
        engine = ProcessEngine.__new__(ProcessEngine)
        engine.proc, engine.sleep_lock, engine.asleep, engine.parked = mock.Mock(), threading.RLock(), True, None
        engine.proc.poll.return_value = None
        why = "the driver could not restore the engine's GPU state (CUresult 2)"
        with mock.patch("serve.engine.process.suspend.resume", return_value=why):
            with self.assertRaises(EngineDied):
                engine.wake()
        self.assertEqual(engine.death_note(), f"waking the model failed ({why})")


class RefusingEngine(SleepyEngine):
    """SleepyEngine whose engine.sleep always refuses, counting every ask."""

    def sleep(self, ram_check=None, timeout=120.0):
        self.sleeps += 1
        raise ValueError("driver said no")


class IdleSleepRefusal(unittest.TestCase):
    """An idle sleep the engine refused stays refused (87e35086c): the idle rounds after it answer without
    asking again, and only a request in between re-arms the retry. Before it every idle round sent the engine
    a SLEEP it would refuse and printed its warning again."""

    def test_a_refused_idle_sleep_is_not_retried_until_the_next_request(self):
        tok = ByteTokenizer()
        engine = RefusingEngine(tok)
        svc = Service(engine, tok, ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja"))
        svc.started_at -= 1.0                                                 # stay distinct from a same-tick time.time()
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            self.assertEqual(svc.sleep(idle_for=0), "unsupported")            # asked the engine, refused
            self.assertEqual(svc.sleep(idle_for=0), "unsupported")            # answered without asking again
        self.assertEqual(engine.sleeps, 1, "the second idle round asked the engine again")
        warnings = [line for line in said.getvalue().splitlines() if "stays awake" in line]
        self.assertEqual(len(warnings), 1, warnings)                          # warned once, not per round
        svc.last_request_at = time.time()                                     # a request happened: retry once
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            self.assertEqual(svc.sleep(idle_for=0), "unsupported")
        self.assertEqual(engine.sleeps, 2, "the sleep was never retried after the next request")
        warnings = [line for line in said.getvalue().splitlines() if "stays awake" in line]
        self.assertEqual(len(warnings), 1, warnings)


class ProcessSleepRefusal(unittest.TestCase):
    """ProcessEngine.sleep itself, not the fake above: a RAM refusal keeps its numbers and the engine is woken again."""

    def engine(self, calls):
        eng = ProcessEngine.__new__(ProcessEngine)
        eng.sleep_lock = threading.Lock()
        eng.parked, eng.asleep = None, False
        eng._vram_command = lambda cmd, timeout=120.0: calls.append(cmd) or {}
        return eng

    def test_a_ram_refusal_keeps_its_numbers_and_wakes_the_engine(self):
        calls = []
        eng = self.engine(calls)
        with self.assertRaises(RamShort) as cm:
            eng.sleep(ram_check=lambda: RamShort(1, 2, 3))
        self.assertEqual(cm.exception.fields, {"ram_free_mib": 1, "state_mib": 2, "keep_mib": 3})
        self.assertEqual(calls, ["SLEEP", "WAKE"])
        self.assertFalse(eng.asleep)

    def test_any_other_refusal_stays_a_plain_value_error(self):
        calls = []
        eng = self.engine(calls)
        with self.assertRaises(ValueError) as cm:
            eng.sleep(ram_check=lambda: "driver said no")
        self.assertNotIsInstance(cm.exception, RamShort)
        self.assertEqual(str(cm.exception), "driver said no")
        self.assertEqual(calls, ["SLEEP", "WAKE"])


if __name__ == "__main__":
    unittest.main()
