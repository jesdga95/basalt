"""Start failure log, the load progress bars and cancelled reads."""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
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
from serve.engine.errors import EngineDied, EngineStartError  # noqa: E402
from serve.engine.process import ProcessEngine  # noqa: E402
from serve.engine.progress import start_failure_hint  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.service_core import prompt_tokens_seen  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.tests.support import Tty  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from serve.tests.test_server import CTX, ROOT  # noqa: E402
from serve.tests.test_engine_events import DoneLineEngine  # noqa: E402


class StartFailureLog(unittest.TestCase):
    """Whatever stopped the engine before READY, the error carries this start's last log lines."""

    def test_the_last_line_of_this_start(self):
        from serve.engine.progress import start_last_line
        d = tempfile.mkdtemp()
        p = Path(d) / "engine.log"
        before = "basalt serve: an earlier start's line\n"
        p.write_text(before + "basalt serve: line 1\nbasalt generate: cannot open the pack\n"
                     "basalt warning: slow disk\n\n", encoding="utf-8")
        self.assertEqual(start_last_line(str(p), len(before.encode())), "cannot open the pack")
        self.assertEqual(start_last_line(str(p), p.stat().st_size), "")   # nothing from this start
        self.assertEqual(start_last_line(None, 0), "")
        self.assertEqual(start_last_line(str(Path(d) / "missing.log"), 0), "")

    def test_the_start_error_has_them(self):
        fake = "import sys\nsys.stderr.write('basalt serve: cannot open the pack packs/x\\n')\nsys.exit(2)\n"
        with tempfile.TemporaryDirectory() as d:
            script, log = Path(d) / "fake_engine.py", Path(d) / "engine.log"
            script.write_text(fake, encoding="utf-8")
            log.write_text("an earlier start\n", encoding="utf-8")
            real = subprocess.Popen
            with mock.patch.object(subprocess, "Popen",
                                   lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)), \
                    mock.patch("serve.engine.process.narrate_start", lambda *a, **k: None):
                with self.assertRaises(EngineStartError) as cm:
                    ProcessEngine("basalt", [], log=str(log))
            self.assertEqual(str(cm.exception), "cannot open the pack packs/x")
            self.assertEqual(cm.exception.log, str(log))

    def test_a_silent_exit_still_says_something(self):
        with tempfile.TemporaryDirectory() as d:
            script, log = Path(d) / "fake_engine.py", Path(d) / "engine.log"
            script.write_text("import sys\nsys.exit(3)\n", encoding="utf-8")
            real = subprocess.Popen
            with mock.patch.object(subprocess, "Popen",
                                   lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)), \
                    mock.patch("serve.engine.process.narrate_start", lambda *a, **k: None):
                with self.assertRaises(EngineStartError) as cm:
                    ProcessEngine("basalt", [], log=str(log))
            self.assertIn("exited before it was ready", str(cm.exception))

    def test_a_failed_reload_says_so_and_raises_engine_died(self):
        eng = mock.Mock(unloaded=True)
        eng.loaded = lambda: False
        eng.restart.side_effect = EngineStartError("no room", "/x/engine.log")
        svc = Service.__new__(Service)
        svc.engine, svc.vision, svc.before_load, svc.min_free_vram_mib = eng, None, None, 0
        svc.vram_reserve, svc.model = None, "M"
        svc.stopping = threading.Event()
        out = io.StringIO()
        with mock.patch.object(Service, "loaded", lambda self: False), \
                mock.patch.object(Service, "_vision_down", lambda self: False), \
                contextlib.redirect_stdout(out):
            with self.assertRaises(EngineDied):
                svc.ensure_loaded()
        self.assertEqual(out.getvalue().splitlines()[-2:], ["[server] error: M did not load: no room",
                                                        "[server] engine log: /x/engine.log"])


    def test_the_engines_own_error_is_the_message(self):
        fake = ("import sys\nsys.stderr.write('basalt generate: GPU 0\\n')\n"
                "sys.stderr.write('basalt error: the experts need 40.0 GiB of RAM, 27.1 GiB is available; use "
                "--resident-experts or --mmap-experts\\n')\nsys.exit(1)\n")
        with tempfile.TemporaryDirectory() as d:
            script, log = Path(d) / "fake_engine.py", Path(d) / "engine.log"
            script.write_text(fake, encoding="utf-8")
            log.write_text("basalt error: an earlier start\n", encoding="utf-8")
            real = subprocess.Popen
            with mock.patch.object(subprocess, "Popen",
                                   lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)), \
                    mock.patch("serve.engine.process.narrate_start", lambda *a, **k: None):
                with self.assertRaises(EngineStartError) as cm:
                    ProcessEngine("basalt", [], log=str(log))
            self.assertEqual(str(cm.exception), "the experts need 40.0 GiB of RAM, 27.1 GiB is available; use "
                                                "--resident-experts or --mmap-experts")

    def test_error_lines(self):
        from serve.engine.progress import engine_error
        self.assertEqual(engine_error("basalt error: x y"), "x y")
        self.assertIsNone(engine_error("basalt error: "))
        self.assertIsNone(engine_error("basalt warning: x"))

    def test_route_warnings_reach_the_start_output(self):
        from serve.engine.progress import engine_warning
        self.assertEqual(
            engine_warning("basalt: warning: --route-tail-skip 9 drops low-ranked missed experts"),
            "--route-tail-skip 9 drops low-ranked missed experts")

    def test_route_prior_warning_reaches_the_start_output(self):
        from serve.engine.progress import engine_warning
        self.assertEqual(
            engine_warning("basalt: warning: --route-prior 0.5 changes expert routing"),
            "--route-prior 0.5 changes expert routing")

    def test_marked_lines_of_any_area(self):
        from serve.engine.progress import engine_error, engine_ram_floor, engine_warning, start_errors
        self.assertEqual(engine_error("basalt generate: error: the weight arena failed"), "the weight arena failed")
        self.assertEqual(engine_error("basalt: error: dec_moe_vram: formats 1 / 2"), "dec_moe_vram: formats 1 / 2")
        self.assertIsNone(engine_error("basalt generate: warning: x"))
        self.assertIsNone(engine_error("basalt generate: no error here, nothing failed"))
        self.assertIsNone(engine_error("CUDA error: out of memory"))
        self.assertEqual(engine_warning("basalt serve: warning: model 60.0 GiB"), "model 60.0 GiB")
        self.assertEqual(engine_warning("basalt warning: older form"), "older form")
        self.assertIsNone(engine_warning("basalt generate: WARNING: not a marker"))
        self.assertIsNone(engine_warning("basalt serve: warning: "))
        self.assertEqual(engine_ram_floor("basalt generate: RAM floor 4.0 GiB"), "4.0 GiB")
        self.assertIsNone(engine_ram_floor("basalt serve: RAM floor 4.0 GiB"))
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "engine.log"
            log.write_text("basalt generate: error: an earlier start\n", encoding="utf-8")
            off = log.stat().st_size
            with open(log, "a", encoding="utf-8") as f:
                f.write("basalt generate: GPU 0\nbasalt generate: warning: slow\nbasalt generate: error: first\n"
                        "basalt serve: error: second\nbasalt serve: no error\n")
            self.assertEqual(start_errors(str(log), off), ["first", "second"])
            from serve.engine.progress import start_last_line
            self.assertEqual(start_last_line(str(log), off), "no error")

    def test_the_draft_head_hint_reads_marked_lines(self):
        d = tempfile.mkdtemp()
        p = Path(d) / "engine.log"
        p.write_text("basalt mtp: warning: the draft head over 106299 tokens needs 348 MiB of VRAM and 120 MiB is free.\n"
                     "basalt mtp: hint: free VRAM (...)\n"
                     "basalt serve: error: mtp: the draft head does not fit\n", encoding="utf-8")
        h = start_failure_hint(str(p), 0)
        self.assertIn("348 MiB", h)
        self.assertIn("free VRAM", h)


class LoadProgress(unittest.TestCase):
    """The engine's `basalt load:` lines: one bar for the whole start, one line when it is done."""

    def test_parse(self):
        from serve.engine.progress import engine_warning, load_progress, load_total
        self.assertEqual(load_progress("basalt load: weights 10 100"), ("weights", 10, 100))
        self.assertIsNone(load_progress("basalt load: ngram 1073741824 3221225472"))   # no phase beside the weights
        self.assertIsNone(load_progress("basalt load: total 100"))
        self.assertIsNone(load_progress("basalt load: weights ten 100"))
        self.assertIsNone(load_progress("basalt load: cuda0 10 100"))        # no per-device lines any more
        self.assertIsNone(load_progress("basalt generate: loaded 3 GiB"))
        self.assertEqual(load_total("basalt load: total 4096"), 4096)
        self.assertIsNone(load_total("basalt load: total many"))
        self.assertIsNone(load_total("basalt load: weights 1 2"))
        self.assertEqual(engine_warning("basalt warning: model 60.0 GiB, free 40.0 GiB"), "model 60.0 GiB, free 40.0 GiB")
        self.assertIsNone(engine_warning("basalt warning: "))
        self.assertIsNone(engine_warning("basalt generate: WARNING: x"))

    def test_log_output_prints_only_the_result(self):
        from serve.engine.progress import LoadBars
        out = io.StringIO()
        bars = LoadBars(out)
        bars.set_total(100 << 30)
        for d in range(0, 101, 5):
            bars.update("weights", d << 30, 100 << 30)
        self.assertEqual(out.getvalue(), "")
        bars.finish()
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].startswith("[server] loaded   100.0GiB "))

    def test_unfinished_start_is_not_reported(self):
        from serve.engine.progress import LoadBars
        out = io.StringIO()
        bars = LoadBars(out)
        bars.set_total(4 << 30)
        bars.update("weights", 1 << 30, 4 << 30)
        bars.finish()
        self.assertEqual(out.getvalue(), "")

    def test_one_bar_for_the_whole_model(self):
        from serve.engine.progress import LoadBars
        out = Tty()
        bars = LoadBars(out, gpus=[2, 3])
        bars.update("weights", 1 << 30, 0)                              # no total yet: a count
        self.assertEqual(out.getvalue().splitlines()[-1].split("\x1b[2K")[-1], "[server] loading model weights    1.0 GiB")
        bars.update("weights", 3 << 30, 4 << 30)
        self.assertEqual(len(bars.lines()), 1)
        self.assertEqual(bars.lines()[0], "[server] loading model weights [" + "=" * 18 + ">" + " " * 5 + "]   3.0/4.0 GiB")
        bars.say("[server] warning: x")
        self.assertIn("\x1b[1A\x1b[2K[server] warning: x\n", out.getvalue())

    def test_the_one_bar_says_where_the_engine_places(self):
        from serve.engine.progress import LoadBars, load_into
        self.assertEqual(load_into("basalt load: into cuda0"), "cuda0")
        self.assertEqual(load_into("basalt load: into ram"), "ram")
        self.assertEqual(load_into("basalt load: into n-gram table"), "n-gram table")   # a part the engine names
        self.assertIsNone(load_into("basalt load: into 5"))
        self.assertIsNone(load_into("basalt load: weights 1 2"))
        out = Tty()
        bars = LoadBars(out, gpus=[2, 3])                               # CUDA ordinals 0, 1 are nvidia-smi 2, 3
        bars.set_total(4 << 30)
        bars.set_stages(["cuda0", "cuda1", "ram"])
        bars.set_into("cuda0")                                          # each card's share in turn, first
        bars.update("weights", 1 << 30, 4 << 30)
        self.assertEqual(bars.lines(), ["[server] loading model weights: cuda2 [" + "=" * 6 + ">" + " " * 17 + "]   1.0/4.0 GiB"])
        bars.set_into("cuda1")
        bars.update("weights", 2 << 30, 4 << 30)
        self.assertEqual(bars.lines(), ["[server] loading model weights: cuda3 [" + "=" * 12 + ">" + " " * 11 + "]   2.0/4.0 GiB"])
        bars.set_into("ram")                                            # then RAM, on the same bar, which stays put
        self.assertEqual(bars.lines(), ["[server] loading model weights: ram   [" + "=" * 12 + ">" + " " * 11 + "]   2.0/4.0 GiB"])
        self.assertTrue(out.getvalue().splitlines()[-1].endswith("ram   [" + "=" * 12 + ">" + " " * 11 + "]   2.0/4.0 GiB"))
        log = io.StringIO()                                             # off a terminal: a change prints nothing,
        bars = LoadBars(log)                                            # a sample of the whole load is no stage's
        bars.set_total(4 << 30)
        bars.set_into("cuda0")
        bars.update("weights", 3 << 30, 4 << 30)
        bars.set_into("ram")
        self.assertEqual(log.getvalue(), "")
        self.assertEqual(bars.lines(), ["[server] loading model weights [" + "=" * 18 + ">" + " " * 5 + "]   3.0/4.0 GiB"])

    def test_four_cards_then_ram_on_one_bar_that_never_shifts(self):
        from serve.engine.progress import LoadBars, load_stages
        stages = load_stages("basalt load: stages cuda0, cuda1, cuda2, cuda3, ram")
        self.assertEqual(stages, ["cuda0", "cuda1", "cuda2", "cuda3", "ram"])
        self.assertEqual(load_stages("basalt load: stages cuda0, n-gram table, ram"), ["cuda0", "n-gram table", "ram"])
        self.assertIsNone(load_stages("basalt load: stages 5"))
        bars = LoadBars(Tty(), gpus=[3, 10, 1, 0])                      # nvidia-smi numbers: cuda10 is the widest
        bars.set_total(10 << 30)
        bars.set_stages(stages)
        seen = []
        for i, target in enumerate(stages):
            bars.set_into(target)
            bars.update("weights", (2 * i + 1) << 30, 10 << 30)
            seen.append(bars.lines()[0])
        heads = [line.split(" [")[0] for line in seen]
        self.assertEqual(heads, ["[server] loading model weights: cuda3 ", "[server] loading model weights: cuda10",
                                 "[server] loading model weights: cuda1 ", "[server] loading model weights: cuda0 ",
                                 "[server] loading model weights: ram   "])
        self.assertEqual(len({line.index("[", 9) for line in seen}), 1)   # the bar starts in one column throughout
        self.assertTrue(seen[-1].endswith("]   9.0/10.0 GiB"))

    G = 1 << 30

    def _start(self, out, gpus, shares, overlap=False):
        """A start as the engine reads it out: the total, each destination's share at 0, then the cards in turn and
        RAM, each share line beside the weights line of its stage. `overlap`: RAM reads land during the card sweep.
        Returns the weights rows drawn per stage."""
        from serve.engine.progress import LoadBars
        bars = LoadBars(out, gpus=gpus)
        total = sum(b for _, b in shares)
        bars.set_total(total)
        bars.update("weights", 0, total)
        for t, b in shares:
            bars.set_share(t, 0, b)
        bars.set_stages([t for t, _ in shares])
        have = {t: 0 for t, _ in shares}
        seen = {}
        for t, b in shares:
            bars.set_into(t)
            for k in (1, 2):
                if overlap and t != "ram" and k == 1:          # a RAM read lands beside the card read
                    have["ram"] += self.G // 4
                    bars.set_share("ram", have["ram"], dict(shares)["ram"])
                have[t] = max(have[t], b * k // 2)
                bars.set_share(t, have[t], b)
                bars.update("weights", sum(have.values()), total)
                seen.setdefault(t, []).append(bars.lines()[0])
        bars.update("weights", total, total)
        bars.finish()
        return seen

    def test_one_card_the_label_carries_the_stages_own_part_and_the_result_splits_the_total(self):
        out = Tty()
        seen = self._start(out, [0], [("cuda0", int(12.5 * self.G)), ("ram", int(64.3 * self.G))])
        self.assertTrue(seen["cuda0"][0].startswith("[server] loading model weights: cuda0  6.2/12.5 ["), seen)
        self.assertTrue(seen["cuda0"][1].startswith("[server] loading model weights: cuda0 12.5/12.5 ["), seen)
        self.assertTrue(seen["ram"][1].startswith("[server] loading model weights: ram   64.3/64.3 ["), seen)
        rows = [r for rs in seen.values() for r in rs]
        self.assertEqual(len({r.index(" [") for r in rows}), 1, rows)   # the bar starts in one column throughout
        loaded = [x.split("\x1b[2K")[-1] for x in out.getvalue().splitlines() if "[server] loaded" in x]
        self.assertEqual(len(loaded), 1)
        self.assertRegex(loaded[0], r"^\[server\] loaded   76\.8GiB \d+\.\ds  cuda0=12\.5GiB ram=64\.3GiB$")

    def test_two_cards_the_result_names_each_card_as_nvidia_smi_numbers_it(self):
        out = Tty()
        self._start(out, [2, 3], [("cuda0", 23 * self.G), ("cuda1", 9 * self.G), ("ram", 40 * self.G)], overlap=True)
        loaded, = [x.split("\x1b[2K")[-1] for x in out.getvalue().splitlines() if "[server] loaded" in x]
        self.assertTrue(loaded.endswith("  cuda2=23.0GiB cuda3=9.0GiB ram=40.0GiB"), loaded)
        self.assertNotIn("placed", out.getvalue())                       # a terminal keeps its one bar

    def test_four_cards_and_ram_keep_one_bar_column_and_a_zero_card_prints_zero(self):
        out = Tty()
        shares = [("cuda0", 30 * self.G), ("cuda1", 14 * self.G), ("cuda2", 0), ("cuda3", 7 * self.G), ("ram", 101 * self.G)]
        seen = self._start(out, [3, 10, 1, 0], shares)
        rows = [r for rs in seen.values() for r in rs]
        self.assertEqual(len({r.index(" [") for r in rows}), 1, rows)
        self.assertTrue(seen["cuda1"][0].startswith("[server] loading model weights: cuda10    7.0/14.0 ["), seen)
        loaded, = [x.split("\x1b[2K")[-1] for x in out.getvalue().splitlines() if "[server] loaded" in x]
        self.assertTrue(loaded.endswith("  cuda3=30.0GiB cuda10=14.0GiB cuda1=0.0GiB cuda0=7.0GiB ram=101.0GiB"), loaded)

    def test_off_a_terminal_each_stage_prints_once_with_its_own_total(self):
        out = io.StringIO()
        self._start(out, [0, 1], [("cuda0", int(23.25 * self.G)), ("cuda1", 0), ("ram", int(55.6 * self.G))], overlap=True)
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 3, lines)                            # no sample of the whole load reads as a stage
        self.assertRegex(lines[0], r"^\[server\] placed   cuda0 23\.2GiB \d+\.\ds$")
        self.assertRegex(lines[1], r"^\[server\] placed   ram 55\.6GiB \d+\.\ds$")
        self.assertRegex(lines[2], r"^\[server\] loaded   78\.8GiB \d+\.\ds  cuda0=23\.2GiB cuda1=0\.0GiB ram=55\.6GiB$")
        self.assertNotIn("\x1b", out.getvalue())

    def test_the_result_parts_add_up_to_the_total_as_printed(self):
        from serve.engine.progress import LoadBars
        for parts in ([1.25, 1.25, 1.25], [12.45, 64.45], [0.04, 0.04, 0.04, 9.88], [3.0, 0.0, 5.0]):
            bars = LoadBars(io.StringIO())
            sizes = [int(p * self.G) for p in parts]
            for i, b in enumerate(sizes):
                bars.set_share(f"cuda{i}", 0, b)
            split = bars.split(sum(sizes))
            got = [float(x.split("=")[1][:-3]) for x in split.split()]
            self.assertEqual(len(got), len(parts), split)
            self.assertAlmostEqual(sum(got), float(f"{sum(sizes) / 2**30:.1f}"), places=6, msg=split)
            for g, p in zip(got, parts):
                self.assertLessEqual(abs(g - p), 0.1 + 1e-9, split)
        self.assertEqual(LoadBars(io.StringIO()).split(10), "")            # an engine that announced no split

    def test_parse_share(self):
        from serve.engine.progress import load_progress, load_share
        self.assertEqual(load_share("basalt load: share cuda0 0 13421772800"), ("cuda0", 0, 13421772800))
        self.assertEqual(load_share("basalt load: share ram 5 9"), ("ram", 5, 9))
        self.assertEqual(load_share("basalt load: share n-gram table 5 9"), ("n-gram table", 5, 9))   # a part by name
        self.assertIsNone(load_share("basalt load: share 5 9"))
        self.assertIsNone(load_share("basalt load: share cuda0 x 9"))
        self.assertIsNone(load_share("basalt load: share cuda0 9"))
        self.assertIsNone(load_progress("basalt load: share cuda0 0 9"))

    def test_a_total_that_grows_or_shrinks_moves_the_bar(self):
        from serve.engine.progress import LoadBars
        bars = LoadBars(io.StringIO())
        bars.update("weights", 2 << 30, 4 << 30)
        bars.update("weights", 3 << 30, 8 << 30)                        # a stage's share was added
        self.assertEqual(bars.progress(), {"percent": 37, "gib": 3.0})
        bars.update("weights", 4 << 30, 4 << 30)                        # a part was left on the file
        self.assertEqual(bars.progress()["gib"], 4.0)

    def test_a_named_part_is_a_share_of_the_one_bar(self):
        """An n-gram table kept in RAM is a part of the start's total under the name the engine gives it: the one row's
        label while the pass places it, and a part of the result line, with no row of its own."""
        from serve.engine.progress import LoadBars, load_into, load_share
        self.assertEqual(load_share("basalt load: share n-gram table 0 3221225472"), ("n-gram table", 0, 3 << 30))
        self.assertEqual(load_share("basalt load: share cuda0 5 10"), ("cuda0", 5, 10))
        self.assertIsNone(load_share("basalt load: share cuda0 5"))
        self.assertEqual(load_into("basalt load: into n-gram table"), "n-gram table")
        self.assertIsNone(load_into("basalt load: into"))
        out = Tty()
        bars = LoadBars(out, gpus=[2, 3])
        bars.set_total(5 << 30)
        for target, total in (("cuda0", 2 << 30), ("n-gram table", 3 << 30)):
            bars.set_share(target, 0, total)
        bars.set_into("cuda0")
        bars.set_share("cuda0", 2 << 30, 2 << 30)
        bars.update("weights", 2 << 30, 5 << 30)
        bars.set_into("n-gram table")
        bars.set_share("n-gram table", 1 << 30, 3 << 30)
        bars.update("weights", 3 << 30, 5 << 30)
        rows = self._screen(out.getvalue())
        self.assertEqual(rows, ["[server] loading model weights: n-gram table 1.0/3.0 [" + "=" * 14 + ">" + " " * 9 + "]   3.0/5.0 GiB"])
        self.assertEqual(bars.progress(), {"percent": 60, "gib": 3.0})
        bars.set_share("n-gram table", 3 << 30, 3 << 30)
        bars.update("weights", 5 << 30, 5 << 30)
        bars.finish()
        self.assertRegex(out.getvalue(), r"\[server\] loaded   5\.0GiB \S+s  cuda2=2\.0GiB n-gram table=3\.0GiB\n")

    @staticmethod
    def _screen(raw: str) -> list[str]:
        """What a terminal shows after `raw`: cursor-up and erase-line moves applied to the written lines."""
        rows, r = [""], 0
        for part in re.split(r"(\x1b\[1A|\x1b\[2K|\n)", raw):
            if part == "\x1b[1A":
                r = max(0, r - 1)
            elif part == "\x1b[2K":
                rows[r] = ""
            elif part == "\n":
                r += 1
                rows += [""] * (r + 1 - len(rows))
            else:
                rows[r] += part
        return [x for x in rows if x]

    def _ple_ram_start(self, out, foreign):
        """The line sequence of a start with the n-gram table in RAM: the table is a part of the one total."""
        from serve.engine import progress
        from serve.engine.progress import LoadBars
        G = 1 << 30
        bars = progress._active = LoadBars(out, gpus=[0, 1])
        try:
            bars.set_total(58 * G)
            bars.set_share("cuda0", 0, 40 * G)
            bars.set_share("n-gram table", 0, 18 * G)
            bars.set_into("cuda0")
            for k in range(1, 9):
                bars.set_share("cuda0", 5 * G * k, 40 * G)
                bars.update("weights", 5 * G * k, 58 * G)
            bars.set_into("n-gram table")
            for k in range(1, 4):
                bars.set_share("n-gram table", 6 * G * k, 18 * G)
                bars.update("weights", (40 + 6 * k) * G, 58 * G)
            if foreign:
                progress.server_line("[server] auto flags: spec 7")
            bars.finish()
        finally:
            progress._active = None

    def test_no_live_row_is_left_after_the_loaded_line(self):
        for foreign in (False, True):
            out = Tty()
            self._ple_ram_start(out, foreign)
            shown = self._screen(out.getvalue())
            self.assertEqual(len([x for x in shown if "loading" in x]), 0, shown)
            self.assertTrue(shown[0].startswith("[server] auto ") if foreign else shown[0].startswith("[server] loaded"), shown)
            self.assertTrue(any(x.startswith("[server] loaded") for x in shown), shown)

    def test_off_a_terminal_only_the_result_line_prints(self):
        out = io.StringIO()
        self._ple_ram_start(out, True)
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 4, lines)
        self.assertTrue(lines[0].startswith("[server] placed   cuda0 40.0GiB "), lines)
        self.assertTrue(lines[1].startswith("[server] placed   n-gram table 18.0GiB "), lines)
        self.assertTrue(lines[2].startswith("[server] auto "), lines)
        self.assertRegex(lines[3], r"^\[server\] loaded   58\.0GiB \S+s  cuda0=40\.0GiB n-gram table=18\.0GiB$")
        self.assertNotIn("\x1b", out.getvalue())

    def test_kv_is_a_line_after_the_result_and_not_a_load(self):
        from serve.engine.progress import LoadBars, load_kv, load_progress
        self.assertEqual(load_kv("basalt load: kv cuda0 4509715660 262144"), ("cuda0", 4509715660, 262144, ""))
        self.assertEqual(load_kv("basalt load: kv slot cuda1 100 5"), ("cuda1", 100, 5, "slot"))
        self.assertEqual(load_kv("basalt load: kv draft cuda0 100 5"), ("cuda0", 100, 5, "draft"))
        self.assertIsNone(load_kv("basalt load: kv cuda0 x 1"))
        self.assertIsNone(load_kv("basalt load: kv other cuda0 1 2"))
        self.assertIsNone(load_kv("basalt load: kv slot cuda1 100 5 900"))      # a line states one size: what is backed
        self.assertIsNone(load_progress("basalt load: kv cuda0 100 5"))
        out = io.StringIO()
        bars = LoadBars(out, gpus=[2, 3])
        bars.set_total(2 << 30)
        bars.set_kv("cuda0", 4 << 30, 262144)
        bars.update("weights", 2 << 30, 2 << 30)
        bars.finish()
        first, second = out.getvalue().splitlines()
        self.assertTrue(first.startswith("[server] loaded   2.0GiB "))   # the allocation is not in the total
        self.assertEqual(second, "[server] kv       4.0GiB cuda2 tokens=262144")

    def test_kv_line_sums_solo_slots_and_draft_per_device(self):
        from serve.engine.progress import LoadBars
        bars = LoadBars(io.StringIO(), gpus=[2, 3])
        bars.set_kv("cuda0", 4 << 30, 262144)
        bars.set_kv("cuda0", 4 << 30, 262144, "slot")
        bars.set_kv("cuda0", 4 << 30, 262144, "slot")
        bars.set_kv("cuda0", 1 << 29, 262144, "draft")
        bars.set_kv("cuda1", 1 << 30, 1000, "slot")
        self.assertEqual(bars.kv_lines(), [
            "[server] kv       12.5GiB cuda2 solo=262144 slots=2x262144 draft=0.5GiB",
            "[server] kv       1.0GiB cuda3 slots=1x1000"])

    def test_an_elastic_kv_line_reads_backed_over_the_ceiling(self):
        """A state that grows with its conversations: what it backs now over the ceiling (that and the room the engine
        states for the device, never the sessions' whole contexts added up), and the tokens the sessions hold together."""
        from serve.engine.process import info_kv_rooms
        from serve.engine.progress import LoadBars, load_kv
        self.assertEqual(info_kv_rooms("INFO kv=int8 kv_room=cuda0:4080218931:262144 spec=8"), [("cuda0", 4080218931, 262144)])
        self.assertEqual(info_kv_rooms("INFO kv_room=cuda0:1:2 kv_room=cuda1:3:4"), [("cuda0", 1, 2), ("cuda1", 3, 4)])
        self.assertEqual(info_kv_rooms("INFO kv=int8 kv_room=cuda0:x:1 kv_room=cuda0:1 kv_room=:1:2 elastic_kv_ceiling=5"), [])
        bars = LoadBars(io.StringIO(), gpus=[2, 3])
        bars.set_kv(*load_kv("basalt load: kv cuda0 536870912 262144"))
        bars.set_kv(*load_kv("basalt load: kv draft cuda0 107374182 262144"))
        bars.set_kv_room(*info_kv_rooms("INFO kv_room=cuda0:4080218931:262144")[0])
        self.assertEqual(bars.kv_lines(), ["[server] kv       0.6/4.4GiB cuda2 elastic ceiling=262144"])
        slots = LoadBars(io.StringIO())
        for _ in range(16):                                    # 16 slots of a 1M context each: 12 GiB a slot when full
            slots.set_kv("cuda0", 1 << 26, 1048576, "slot")
        slots.set_kv_room("cuda0", 10 << 30, 962560)
        self.assertEqual(slots.kv_lines(), ["[server] kv       1.0/11.0GiB cuda0 elastic slots=16 ceiling=962560"])

    def test_a_kv_room_marks_only_its_own_device(self):
        from serve.engine.progress import LoadBars
        bars = LoadBars(io.StringIO())
        bars.set_kv("cuda0", 1 << 29, 262144)
        bars.set_kv("cuda1", 1 << 30, 262144)
        bars.set_kv_room("cuda0", 5 << 29, 200000)
        bars.set_kv_room("cuda2", 2 << 30, 150000)             # a device whose state backs nothing at start
        self.assertEqual(bars.kv_lines(), ["[server] kv       0.5/3.0GiB cuda0 elastic ceiling=200000",
                                           "[server] kv       1.0GiB cuda1 tokens=262144",
                                           "[server] kv       0.0/2.0GiB cuda2 elastic ceiling=150000"])

    def test_the_kv_room_said_before_ready_reaches_the_kv_line(self):
        """The room comes with the INFO facts, which all precede READY: the narrator takes what its caller gathered once
        `done` is set, so the line never depends on when the engine's log lines land."""
        from serve.engine.progress import narrate_start
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, "engine.log")
            with open(log, "w") as f:
                f.write("basalt load: kv slot cuda0 120712704 1048576\nbasalt load: kv slot cuda0 0 1048576\n")
            done = threading.Event()
            rooms = [("cuda0", 11282677760, 936960)]
            done.set()
            out = io.StringIO()
            narrate_start(log, 0, done, out=out, kv_rooms=rooms)
            plain = io.StringIO()
            narrate_start(log, 0, done, out=plain)
        self.assertEqual(out.getvalue().splitlines(), ["[server] kv       0.1/10.6GiB cuda0 elastic slots=2 ceiling=936960"])
        self.assertEqual(plain.getvalue().splitlines(), ["[server] kv       0.1GiB cuda0 slots=2x1048576"])

    def test_names_follow_the_picked_cards(self):
        from serve.engine.progress import LoadBars
        self.assertEqual(LoadBars(gpus=[2, 3]).key("cuda1"), "cuda3")
        self.assertEqual(LoadBars().key("cuda1"), "cuda1")

    def test_narrator_shows_warnings_and_the_result(self):
        from serve.engine.progress import narrate_start
        d = tempfile.mkdtemp()
        log = Path(d) / "engine.log"
        log.write_text("basalt load: total 200\nbasalt warning: model 1.0 GiB, free VRAM + RAM 0.5 GiB: slow\n"
                       "basalt load: weights 0 200\nbasalt generate: expert arena: resident, 31.64 GiB\n"
                       "basalt load: weights 100 200\nbasalt load: weights 200 200\n"
                       "basalt generate: session is up (engine 1)\n", encoding="utf-8")
        done, out = threading.Event(), io.StringIO()
        with contextlib.redirect_stdout(out):
            t = threading.Thread(target=narrate_start, args=(str(log), 0, done))
            t.start()
            time.sleep(0.6)
            done.set()
            t.join(5)
        lines = out.getvalue().splitlines()
        self.assertEqual(lines[0], "[server] warning: model 1.0 GiB, free VRAM + RAM 0.5 GiB: slow")
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[1].startswith("[server] loaded   0.0GiB "))

    def test_narrator_shows_the_ram_floor_line(self):
        from serve.engine.progress import engine_ram_floor, narrate_start
        text = "9.3 GiB (2.0 margin + 7.3 cache), 20.0 GiB experts on SSD, RAM copy <= 12.0 of 30.0 GiB"
        self.assertEqual(engine_ram_floor("basalt generate: RAM floor " + text), text)
        self.assertIsNone(engine_ram_floor("basalt generate: RAM floor "))
        self.assertIsNone(engine_ram_floor("basalt generate: session is up"))
        d = tempfile.mkdtemp()
        log = Path(d) / "engine.log"
        log.write_text("basalt generate: RAM floor " + text + "\nbasalt generate: session is up (engine 1)\n", encoding="utf-8")
        done, out = threading.Event(), io.StringIO()
        with contextlib.redirect_stdout(out):
            t = threading.Thread(target=narrate_start, args=(str(log), 0, done))
            t.start()
            time.sleep(0.6)
            done.set()
            t.join(5)
        self.assertEqual(out.getvalue().splitlines()[0], "[server] ram      floor " + text)

    def test_planning_is_said_before_the_bar(self):
        from serve.engine.progress import load_planning, narrate_start
        self.assertTrue(load_planning("basalt load: planning"))
        self.assertFalse(load_planning("basalt load: total 4096"))
        d = tempfile.mkdtemp()
        log = Path(d) / "engine.log"
        log.write_text("basalt load: planning\nbasalt load: total 4096\nbasalt load: weights 0 4096\n", encoding="utf-8")
        done, out = threading.Event(), Tty()
        t = threading.Thread(target=narrate_start, args=(str(log), 0, done), kwargs={"out": out})
        t.start()
        time.sleep(0.6)
        done.set()
        t.join(5)
        text = out.getvalue()
        self.assertIn("[server] planning weight allocation", text)
        self.assertLess(text.index("planning weight allocation"), text.index("loading model weights"))

    def test_the_warm_line_is_said_below_the_settled_bar(self):
        from serve.engine.progress import load_warm, narrate_start
        self.assertTrue(load_warm("basalt load: warm"))
        self.assertFalse(load_warm("basalt load: warm 1 2"))
        self.assertFalse(load_warm("basalt load: planning"))
        d = tempfile.mkdtemp()
        log = Path(d) / "engine.log"
        log.write_text("basalt load: total 4096\nbasalt load: weights 4096 4096\nbasalt load: warm\n", encoding="utf-8")
        done, out = threading.Event(), Tty()
        t = threading.Thread(target=narrate_start, args=(str(log), 0, done), kwargs={"out": out})
        t.start()
        time.sleep(0.6)
        done.set()
        t.join(5)
        text = out.getvalue()
        self.assertIn("[server] warming the prompt path", text)
        self.assertLess(text.rindex("loading model weights"), text.index("warming the prompt path"))
        self.assertLess(text.index("warming the prompt path"), text.index("[server] loaded"))

    def test_the_copy_line_is_said_below_the_settled_bar(self):
        """The engine's tail line can land before the last weights line does; it is held until the bars settle,
        then prints below them, never above the load it follows."""
        from serve.engine.progress import load_copy, narrate_start
        from serve.util.console import tagged
        self.assertEqual(load_copy("basalt load: copy 18120000000"), 18120000000)
        self.assertIsNone(load_copy("basalt load: copy ten"))
        self.assertIsNone(load_copy("basalt load: weights 1 2"))
        d = tempfile.mkdtemp()
        log = Path(d) / "engine.log"
        log.write_text("basalt load: total 4096\nbasalt load: copy 18120000000\nbasalt load: weights 4096 4096\n",
                       encoding="utf-8")
        done, out = threading.Event(), Tty()
        t = threading.Thread(target=narrate_start, args=(str(log), 0, done), kwargs={"out": out})
        t.start()
        time.sleep(0.6)
        done.set()
        t.join(5)
        text = out.getvalue()
        self.assertIn(tagged("copy", "18.12 GB more from the file, past the weights' total"), text)
        self.assertLess(text.rindex("loading model weights"), text.index("past the weights' total"))
        # off a terminal there is no bar to settle around: the line goes as it arrives
        plain = io.StringIO()
        done2 = threading.Event()
        done2.set()
        narrate_start(str(log), 0, done2, out=plain)
        self.assertIn("past the weights' total", plain.getvalue())

    def test_two_tail_lines_keep_their_order(self):
        """Two tail lines in one start: the copy line, held until the bars settle, and the warm line after it.
        Both print below the settled bar, in the order the engine said them."""
        from serve.engine.progress import narrate_start
        from serve.util.console import tagged
        d = tempfile.mkdtemp()
        log = Path(d) / "engine.log"
        log.write_text("basalt load: total 4096\nbasalt load: copy 4096000000\n"
                       "basalt load: weights 4096 4096\nbasalt load: warm\n", encoding="utf-8")
        done, out = threading.Event(), Tty()
        t = threading.Thread(target=narrate_start, args=(str(log), 0, done), kwargs={"out": out})
        t.start()
        time.sleep(0.6)
        done.set()
        t.join(5)
        text = out.getvalue()
        self.assertIn(tagged("copy", "4.10 GB more from the file, past the weights' total"), text)
        self.assertLess(text.rindex("loading model weights"), text.index("past the weights' total"))
        self.assertLess(text.index("past the weights' total"), text.index("warming the prompt path"))
        self.assertLess(text.index("warming the prompt path"), text.index("[server] loaded"))

    def test_an_engine_without_a_total_counts_bytes(self):
        from serve.engine.progress import narrate_start
        d = tempfile.mkdtemp()
        log = Path(d) / "engine.log"
        log.write_text("basalt load: weights 0 0\nbasalt load: weights 100 0\n", encoding="utf-8")
        done, out = threading.Event(), Tty()
        t = threading.Thread(target=narrate_start, args=(str(log), 0, done), kwargs={"out": out})
        t.start()
        time.sleep(0.6)
        done.set()
        t.join(5)
        text = out.getvalue()
        self.assertIn("[server] loading model weights    0.0 GiB", text)
        self.assertNotIn("[=", text)


class CancelledRead(unittest.TestCase):
    """A request cancelled mid-read is recorded with the tokens the engine read, not the whole prompt."""

    def test_parse_done_read_field(self):
        e = SimpleNamespace()
        ProcessEngine._parse_done(e, "DONE 0 98179 17565.0 0.0 cancel 0 0 0 0 0 0 0 0.0 12288")
        self.assertEqual((e.last["prompt_tokens"], e.last["prompt_read"], e.last["finish"]), (98179, 12288, "cancel"))
        ProcessEngine._parse_done(e, "DONE 0 98179 17565.0 0.0 cancel 0 0 0 0 0 0 0 0.0")
        self.assertNotIn("prompt_read", e.last)

    def test_prompt_tokens_seen(self):
        last = {"finish": "cancel", "reused": 1000, "prompt_read": 2000}
        self.assertEqual(prompt_tokens_seen(98179, last), 3000)
        self.assertEqual(prompt_tokens_seen(98179, {**last, "finish": "stop"}), 98179)   # read in full: all of it
        self.assertEqual(prompt_tokens_seen(98179, {"finish": "cancel", "reused": 0}), 98179)   # an older engine
        self.assertEqual(prompt_tokens_seen(98179, {}), 98179)                          # no DONE at all
        self.assertEqual(prompt_tokens_seen(10, {**last, "prompt_read": 50}), 10)       # never past the prompt

    def test_history_counts_the_prompt_read(self):
        tok = ByteTokenizer()
        engine = DoneLineEngine(tok, "</think>\n\nok", max_context=CTX, done_lines=[
            "DONE 0 20 400.0 0.0 cancel 0 0 0 0 0 0 0 0.0 8",      # stopped after 8 prompt tokens
            "DONE 4 20 40.0 30.0 stop 0 0 0 0 0 0 0 0.0 20",
            "DONE 0 20 400.0 0.0 cancel 0 0 0"])                   # an older engine: no read count
        svc = Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            for _ in range(3):
                body = json.dumps({"model": "basalt", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}]})
                with urllib.request.urlopen(urllib.request.Request(base + "/v1/chat/completions", data=body.encode(),
                                                                   headers={"Content-Type": "application/json"}),
                                            timeout=30) as r:
                    self.assertEqual(r.status, 200)
            with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
                m = json.loads(r.read())
        finally:
            httpd.shutdown()
            httpd.server_close()
        rows = m["requests"][::-1]                                # oldest first
        total = rows[1]["prompt_tokens"]
        self.assertGreater(total, 8)
        self.assertEqual([r["prompt_tokens"] for r in rows], [8, total, total])
