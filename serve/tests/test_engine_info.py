"""INFO lines: the engine's facts before READY, and the ones it updates later (the elastic KV ceiling), wherever they
come between the reply lines; the room of a growing session state, which the start's kv line prints."""
from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve.engine.process import ProcessEngine, info_facts

FAKE = r'''
import sys
print("INFO engine=fake context=4096 elastic_kv_ceiling=50176", flush=True)
print("READY 4096 stop", flush=True)
for raw in sys.stdin:
    if raw.startswith("GEN"):
        print("T 65", flush=True)
        print("INFO elastic_kv_ceiling=49920", flush=True)
        print("T 66", flush=True)
        print("DONE 2 3 1.0 1.0 length 0 0 0", flush=True)
        print("INFO elastic_kv_ceiling=48896", flush=True)
    elif raw.startswith("QUIT"):
        break
'''

ROOM = r'''
import sys
print("INFO engine=fake context=4096 kv_room=cuda0:2147483648:150000", flush=True)
print("READY 4096 stop", flush=True)
for raw in sys.stdin:
    if raw.startswith("QUIT"):
        break
'''
TWO_ROOMS = ROOM.replace("kv_room=cuda0:2147483648:150000", "kv_room=cuda0:2147483648:150000 kv_room=cuda1:1073741824:150000")
FLOORED = r'''
import sys
print("INFO engine=fake context=4096 kv_room=cuda0:4026531840:1310720 kv_floor=cuda0:4294967296", flush=True)
print("READY 4096 stop", flush=True)
for raw in sys.stdin:
    if raw.startswith("QUIT"):
        break
'''


class EngineInfo(unittest.TestCase):
    def test_the_facts_parse_as_numbers_where_they_are(self):
        self.assertEqual(info_facts("INFO a=1 b=-2 kv=int8 c= d=--1 e=²\n"),
                         {"a": 1, "b": -2, "kv": "int8", "c": "", "d": "--1", "e": "²"})

    def test_the_speculation_words_of_the_session_banner_keep_their_values(self):
        line = "INFO logit_bias=151936 context=32768 spec=8 mtp_max=6 lookup=3 batch_slots=2 engine=0.7.2\n"
        self.assertEqual(info_facts(line)["mtp_max"], 6)
        self.assertEqual(info_facts(line)["lookup"], 3)
        self.assertEqual(info_facts(line)["spec"], 8)

    def test_a_later_info_line_updates_the_fact_and_stays_out_of_the_reply(self):
        with tempfile.TemporaryDirectory() as d:
            script, log = Path(d) / "fake_engine.py", Path(d) / "engine.log"
            script.write_text(FAKE, encoding="utf-8")
            real = subprocess.Popen
            with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(
                    subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
                engine = ProcessEngine("basalt", [], log=str(log))
                self.addCleanup(engine.close)
                self.assertEqual(engine.info["elastic_kv_ceiling"], 50176)      # the startup value
                self.assertEqual(engine.info["engine"], "fake")
                out = [t for t in engine.generate([1, 2, 3], 4, {}, threading.Event()) if t is not None]
            self.assertEqual(out, [65, 66])                                      # the tokens, nothing else
            self.assertEqual(engine.last["generated"], 2)
            deadline = time.monotonic() + 10                                     # the line after DONE, between requests
            while engine.info.get("elastic_kv_ceiling") != 48896 and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertEqual(engine.info["elastic_kv_ceiling"], 48896)
            self.assertEqual(engine.info["engine"], "fake")                      # the other facts stay
            engine.close()
            self.assertNotIn("elastic_kv_ceiling", log.read_text(encoding="utf-8"))   # a protocol line, not a log line

    def test_the_kv_room_said_before_ready_is_the_ceiling_of_the_starts_kv_line(self):
        with tempfile.TemporaryDirectory() as d:
            script, log = Path(d) / "fake_engine.py", Path(d) / "engine.log"
            script.write_text(ROOM, encoding="utf-8")
            real = subprocess.Popen
            console = io.StringIO()
            with contextlib.redirect_stdout(console), mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}), \
                    mock.patch.object(subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
                engine = ProcessEngine("basalt", [], log=str(log))
                self.addCleanup(engine.close)
            engine.close()
            self.assertIn("[server] kv       0.0/2.0GiB cuda0 elastic ceiling=150000", console.getvalue().splitlines())

    def test_two_kv_room_words_give_two_kv_lines_with_one_ceiling(self):
        with tempfile.TemporaryDirectory() as d:
            script, log = Path(d) / "fake_engine.py", Path(d) / "engine.log"
            script.write_text(TWO_ROOMS, encoding="utf-8")
            real = subprocess.Popen
            console = io.StringIO()
            with contextlib.redirect_stdout(console), mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}), \
                    mock.patch.object(subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
                engine = ProcessEngine("basalt", [], log=str(log))
                self.addCleanup(engine.close)
            engine.close()
            lines = console.getvalue().splitlines()
            self.assertIn("[server] kv       0.0/2.0GiB cuda0 elastic ceiling=150000", lines)
            self.assertIn("[server] kv       0.0/1.0GiB cuda1 elastic ceiling=150000", lines)

    def test_a_kv_floor_before_ready_reads_held_and_not_elastic(self):
        with tempfile.TemporaryDirectory() as d:
            script, log = Path(d) / "fake_engine.py", Path(d) / "engine.log"
            script.write_text(FLOORED, encoding="utf-8")
            real = subprocess.Popen
            console = io.StringIO()
            with contextlib.redirect_stdout(console), mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}), \
                    mock.patch.object(subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
                engine = ProcessEngine("basalt", [], log=str(log))
                self.addCleanup(engine.close)
            engine.close()
            self.assertIn("[server] kv       held 4.0/4.0GiB cuda0 ceiling=1310720", console.getvalue().splitlines())


if __name__ == "__main__":
    unittest.main()
