"""ColorStream styles terminal output by line shape and severity, leaving print sites and redirected output plain."""
import io
import os
import re
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve.config import model_line
from serve.engine.progress import LoadBars
from serve.server import engine_echo
from serve.service_core import done_line
from serve.tests.support import Tty
from serve.util.console import ANSI, RESET, TRUECOLOR, color_on, tagged, turn_on_ansi
from serve.util.logbuf import ANSI as ANSI_RE, ColorStream, LogBuffer, TeeStream

ACCENT, BOLD, GRAY = TRUECOLOR["accent"], TRUECOLOR["label"], TRUECOLOR["dim"]
GREEN, RED, YELLOW = TRUECOLOR["ok"], TRUECOLOR["err"], TRUECOLOR["warn"]
PREFIX = f"{GRAY}[server]{RESET} "


def strip_sgr(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


class ConsoleStyling(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.dict(os.environ, {"TERM": "xterm", "NO_COLOR": "", "COLORTERM": "truecolor"}))
        self.raw = Tty()
        self.stream = ColorStream.wrap(self.raw)

    def paint(self, line: str) -> str:
        return self.stream.paint(line)

    def test_palette_matches_web_css(self):
        css = (Path(__file__).parents[1] / "web/app.css").read_text(encoding="utf-8")
        tokens = dict(re.findall(r"--([\w-]+):\s*([^;]+);", css.split(":root {", 1)[1].split("}", 1)[0]))
        for role, code in TRUECOLOR.items():
            value = tokens[{"dim": "fg-3", "secondary": "fg-2", "value": "fg", "label": "fg"}.get(role, role)]
            if value.startswith("var(--"):
                value = tokens[value[6:-1]]
            rgb = ";".join(map(str, bytes.fromhex(value[1:])))
            self.assertTrue(code.endswith(f"38;2;{rgb}m"), role)

    def test_plain_off_terminal_and_with_no_color_or_dumb_term(self):
        plain = io.StringIO()
        self.assertIs(ColorStream.wrap(plain), plain)
        with mock.patch.dict(os.environ, {"NO_COLOR": "1"}):
            self.assertFalse(color_on(self.raw))
            self.assertIs(ColorStream.wrap(self.raw), self.raw)
        with mock.patch.dict(os.environ, {"TERM": "dumb"}):
            self.assertFalse(color_on(self.raw))
            self.assertIs(ColorStream.wrap(self.raw), self.raw)

    def test_a_stream_without_a_console_is_left_alone(self):
        turn_on_ansi(io.StringIO())
        turn_on_ansi(None)

    @unittest.skipUnless(os.name == "nt", "a Windows console has the setting")
    def test_ansi_mode_is_turned_on_in_a_windows_console(self):
        # a console of its own: the test run's may be redirected or have the mode on already
        code = ("import ctypes, msvcrt, sys\n"
                "from serve.util.console import turn_on_ansi\n"
                "out, k32, mode = open('CONOUT$', 'w'), ctypes.WinDLL('kernel32'), ctypes.c_ulong()\n"
                "handle = ctypes.c_void_p(msvcrt.get_osfhandle(out.fileno()))\n"
                "k32.SetConsoleMode(handle, 3)\n"            # a new console: processed and wrapped output, no ANSI
                "turn_on_ansi(out)\n"
                "k32.GetConsoleMode(handle, ctypes.byref(mode))\n"
                "sys.exit(mode.value)\n")
        hidden = subprocess.STARTUPINFO(dwFlags=subprocess.STARTF_USESHOWWINDOW, wShowWindow=subprocess.SW_HIDE)
        child = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parents[2], startupinfo=hidden,
                               creationflags=subprocess.CREATE_NEW_CONSOLE, timeout=60)
        self.assertEqual(child.returncode, 7)

    def test_ansi_fallback_without_colorterm(self):
        with mock.patch.dict(os.environ, {"COLORTERM": ""}):
            stream = ColorStream.wrap(Tty())
            self.assertEqual(stream.paint("[server] live | s1 tg=10/100 50.0t/s | total 50t/s"),
                             f"{ANSI['dim']}[server]{RESET} {ANSI['accent']}live{RESET} | {ANSI['label']}s1{RESET} "
                             f"{ANSI['dim']}tg={RESET}10/100 {ANSI['label']}50.0t/s{RESET} | total "
                             f"{ANSI['label']}50t/s{RESET}")

    def test_severity_and_indented_engine_error_report(self):
        out = Tty()
        logs = LogBuffer()
        tee = TeeStream(ColorStream.wrap(out), logs, "srv")
        engine = SimpleNamespace(loading=False, known_ctx=4096, log_ready_pos=10)
        with redirect_stdout(tee):
            cb = engine_echo(engine)
            for line in ("basalt serve: warning: slow", "basalt serve: error: stall", "  pool: 0 waiting",
                         "basalt serve: info: fine"):
                cb(line, 100)
        self.assertEqual(out.getvalue(), f"{YELLOW}basalt serve: warning: slow{RESET}\n"
                                         f"{RED}basalt serve: error: stall{RESET}\n"
                                         f"{RED}  pool: 0 waiting{RESET}\n")
        self.assertEqual(self.paint(tagged("warning", "low RAM")), f"{YELLOW}[server] warning  low RAM{RESET}")
        self.assertEqual(self.paint(tagged("error", "no room")), f"{RED}[server] error    no room{RESET}")

    def test_tagged_and_model_lines_stay_plain_at_call_site_and_color_on_stream(self):
        raw_legend = tagged("legend", "pp=prompt read")
        self.assertEqual(raw_legend, "[server] legend   pp=prompt read")
        self.assertEqual(self.paint(raw_legend), f"{PREFIX}{BOLD}legend{RESET}   {GRAY}pp={RESET}prompt read")

        self.assertEqual(self.paint(tagged("ready", "url")), f"{PREFIX}{GREEN}ready{RESET}    url")
        self.assertEqual(self.paint(tagged("loaded", "30GiB")), f"{PREFIX}{GREEN}loaded{RESET}   30GiB")
        self.assertEqual(self.paint("[server] planning weight allocation"),
                         f"{PREFIX}{BOLD}planning{RESET} weight allocation")
        self.assertEqual(self.paint("[server] engine log: /tmp/run a=b.log"),
                         f"{PREFIX}{BOLD}engine log:{RESET} /tmp/run a=b.log")

        raw_model = model_line("Model", 7, ["disk-cache=0MiB", "top_p=0.95", "alias=s1", "flag"])
        self.assertEqual(raw_model, "[server] Model   disk-cache=0MiB top_p=0.95 alias=s1 flag")
        self.assertEqual(self.paint(raw_model),
                         f"{PREFIX}{ACCENT}Model{RESET}   {GRAY}disk-cache={RESET}0MiB "
                         f"{GRAY}top_p={RESET}0.95 {GRAY}alias={RESET}s1 flag")

    def test_loaded_colors_complete_destination_names(self):
        line = tagged("loaded", "5.0GiB 1.2s  cuda0=2.0GiB n-gram table=3.0GiB")
        styled = self.paint(line)
        self.assertIn(f"{GREEN}loaded{RESET}", styled)
        self.assertIn(f"{GRAY}cuda0={RESET}2.0GiB {GRAY}n-gram table={RESET}3.0GiB", styled)
        self.assertEqual(ANSI_RE.sub("", styled), line)

    def test_done_line_colors_by_outcome_and_keeps_log_buffer_plain(self):
        logs = LogBuffer()
        tee = TeeStream(self.stream, logs, "srv")
        for reason, cancelled, end, code in [
            ("stop", False, "stop", GREEN), ("length", False, "length", YELLOW),
            ("error", False, "error", RED), ("stop", True, "cancelled", BOLD),
            ("disconnect", False, "disconnect", BOLD), ("cancel", False, "cancelled", BOLD),
        ]:
            raw = done_line(0, 128, 20, reason, cancelled, None, 0.5, 42.3)
            self.assertNotIn("\x1b", raw)
            tee.write(raw + "\n")
            styled = self.raw.getvalue().splitlines()[-1]
            self.assertEqual(ANSI_RE.sub("", styled), raw)
            self.assertIn(f"{BOLD}s1{RESET} {code}done{RESET}", styled)
            self.assertIn(f"{GRAY}end={RESET}{code}{end}{RESET}", styled)
            self.assertIn(f"{BOLD}42.3t/s{RESET}", styled)
            self.assertEqual(logs.since(0)[0][-1]["msg"], raw.removeprefix("[server] "))

    def test_read_and_live_lines(self):
        read_raw = "[server] s1 read  pp=1024 850t/s 1s"
        self.assertEqual(self.paint(read_raw),
                         f"{PREFIX}{BOLD}s1{RESET} {ACCENT}read{RESET}  {GRAY}pp={RESET}1024 {BOLD}850t/s{RESET} 1s")
        live_raw = "[server] live | s1 tg=920/20000 920.6t/s | total 921t/s"
        self.assertEqual(self.paint(live_raw),
                         f"{PREFIX}{ACCENT}live{RESET} | {BOLD}s1{RESET} {GRAY}tg={RESET}920/20000 "
                         f"{BOLD}920.6t/s{RESET} | total {BOLD}921t/s{RESET}")

    def test_load_bars_fit_plain_then_style_on_stream(self):
        out = Tty()
        stream = ColorStream.wrap(out)
        bars = LoadBars(stream)
        bars.set_into("cuda0")
        bars.set_share("cuda0", 1 << 30, 4 << 30)
        bars.update("weights", 1 << 30, 4 << 30)
        with mock.patch.object(bars, "_rate", return_value="  123 MB/s"):
            full, = bars.lines()
            self.assertNotIn("\x1b", full)
            styled = stream.paint("\x1b[2K" + full)
            self.assertTrue(styled.startswith("\x1b[2K"))
            self.assertEqual(strip_sgr(styled[4:]), full)
            self.assertIn(f"{ACCENT}loading{RESET}", styled)
            self.assertIn(f"{BOLD}cuda0{RESET}", styled)
            self.assertIn(f"{ACCENT}======>", styled)
            self.assertIn(f"{TRUECOLOR['secondary']}  123 MB/s{RESET}", styled)
            for cols in (12, 49, 70, 90, 150):
                with mock.patch.object(out, "fileno", return_value=1), \
                        mock.patch("os.get_terminal_size", return_value=os.terminal_size((cols, 40))):
                    plain, = bars._fitted()
                    painted = stream.paint("\x1b[2K" + plain)[4:]
                    self.assertLess(len(plain), cols)
                    self.assertEqual(strip_sgr(painted), plain)
                    self.assertNotIn("\x1b", plain)
                    self.assertEqual(painted.count("\x1b["), 2 * painted.count(RESET))


if __name__ == "__main__":
    unittest.main()
