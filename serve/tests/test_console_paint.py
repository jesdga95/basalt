"""console.paint colors a console line on a terminal and leaves it plain off one, as ColorStream does."""
import io
import os
import unittest
from contextlib import redirect_stdout
from unittest import mock

from serve.tests.support import Tty
from serve.util.console import RESET, TRUECOLOR, paint, tagged

ACCENT, BOLD, GRAY = TRUECOLOR["accent"], TRUECOLOR["label"], TRUECOLOR["dim"]
GREEN, RED, YELLOW = TRUECOLOR["ok"], TRUECOLOR["err"], TRUECOLOR["warn"]


@mock.patch.dict(os.environ, {"TERM": "xterm", "COLORTERM": "truecolor"})
class Paint(unittest.TestCase):
    def painted(self, text, family):
        out = Tty()
        with mock.patch.dict(os.environ, {}, clear=False), redirect_stdout(out):
            os.environ.pop("NO_COLOR", None)
            return paint(text, family)

    def test_terminal_colors_by_family(self):
        self.assertEqual(self.painted("[server] s1 done  tg=20", "ok"), f"{GREEN}[server] s1 done  tg=20{RESET}")
        self.assertEqual(self.painted("[server] live | s1", "dim"), f"{GRAY}[server] live | s1{RESET}")
        self.assertEqual(self.painted("basalt serve: warning: low", "warn"),
                         f"{YELLOW}basalt serve: warning: low{RESET}")
        self.assertEqual(self.painted("basalt serve: error: boom", "err"),
                         f"{RED}basalt serve: error: boom{RESET}")

    def test_plain_off_a_terminal(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(paint("[server] s1 done  tg=20", "ok"), "[server] s1 done  tg=20")
        self.assertEqual(out.getvalue(), "")                                 # paint returns, it does not print

    def test_no_color_disables(self):
        out = Tty()
        with mock.patch.dict(os.environ, {"NO_COLOR": "1"}, clear=False), redirect_stdout(out):
            self.assertEqual(paint("[server] live | s1", "dim"), "[server] live | s1")

    def test_empty_no_color_still_colors(self):
        out = Tty()
        with mock.patch.dict(os.environ, {"NO_COLOR": ""}, clear=False), redirect_stdout(out):
            self.assertTrue(paint("[server] live | s1", "dim").startswith(GRAY))


@mock.patch.dict(os.environ, {"TERM": "xterm", "COLORTERM": "truecolor"})
class Tagged(unittest.TestCase):
    def test_legend_dims_only_the_key(self):
        with mock.patch.dict(os.environ, {}, clear=False), redirect_stdout(Tty()):
            os.environ.pop("NO_COLOR", None)
            self.assertEqual(tagged("legend", "pp=prompt read"),
                             f"{GRAY}[server]{RESET} {BOLD}legend{RESET}   {GRAY}pp={RESET}prompt read")

    def test_a_warning_or_error_label_is_left_for_the_stream_to_color(self):
        with mock.patch.dict(os.environ, {"NO_COLOR": ""}), redirect_stdout(Tty()):
            self.assertEqual(tagged("warning", "low RAM"), "[server] warning  low RAM")
            self.assertEqual(tagged("error", "no room"), "[server] error    no room")

    def test_plain_off_a_terminal(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(tagged("ready", "http://127.0.0.1:8080/v1"),
                             "[server] ready    http://127.0.0.1:8080/v1")


class ConsoleOutput(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.dict(os.environ, {"TERM": "xterm", "NO_COLOR": "", "COLORTERM": "truecolor"}))
        self.out = self.enterContext(redirect_stdout(Tty()))

    def test_palette_matches_web_css(self):
        import re
        from pathlib import Path
        css = (Path(__file__).parents[1] / "web/app.css").read_text(encoding="utf-8")
        tokens = dict(re.findall(r"--([\w-]+):\s*([^;]+);", css.split(":root {", 1)[1].split("}", 1)[0]))
        for role, code in TRUECOLOR.items():
            value = tokens[{"dim": "fg-3", "secondary": "fg-2", "value": "fg", "label": "fg"}.get(role, role)]
            if value.startswith("var(--"):
                value = tokens[value[6:-1]]
            rgb = ";".join(map(str, bytes.fromhex(value[1:])))
            self.assertTrue(code.endswith(f"38;2;{rgb}m"), role)

    def test_stream_uses_the_same_palette_as_writers(self):
        from serve.util.logbuf import ColorStream
        stream = ColorStream.wrap(self.out)
        for marker, family in (("warning", "warn"), ("error", "err")):
            line = f"[server] {marker}: message"
            self.assertEqual(stream.paint(line), paint(line, family))
        self.assertEqual(stream.paint("[server] message"), paint("[server]", "dim") + " message")

    def test_accent_and_ready(self):
        from serve.config import model_line
        prefix = f"{GRAY}[server]{RESET} "
        self.assertEqual(model_line("Model", 7, ["kv=int8"]), prefix + f"{ACCENT}Model{RESET}   {GRAY}kv={RESET}int8")
        self.assertEqual(tagged("ready", "url"), prefix + f"{GREEN}ready{RESET}    url")
        self.assertEqual(tagged("loaded", "30GiB"), prefix + f"{GREEN}loaded{RESET}   30GiB")
        del os.environ["COLORTERM"]
        self.assertEqual(paint("live", "accent"), "\x1b[1;96mlive" + RESET)

    def test_startup_labels_preserve_plain_text(self):
        from serve.util.logbuf import ANSI
        for label, text in (("engine log:", "/tmp/run a=b.log"), ("planning", "weight allocation")):
            line = tagged(label, text)
            self.assertEqual(line, f"{GRAY}[server]{RESET} {BOLD}{label}{RESET} {text}")
            self.assertEqual(ANSI.sub("", line), f"[server] {label} {text}")

    def test_load_bar_fits_before_styling(self):
        from serve.engine.progress import LoadBars
        from serve.tests.support import strip_sgr
        bars = LoadBars()
        bars.set_into("cuda0")
        bars.set_share("cuda0", 1 << 30, 4 << 30)
        bars.update("weights", 1 << 30, 4 << 30)
        with mock.patch.object(bars, "_rate", return_value="  123 MB/s"):
            full, = bars.lines()
            styled, = bars._fitted()
            self.assertEqual(strip_sgr(styled), full)
            self.assertIn(f"{ACCENT}loading{RESET}", styled)
            self.assertIn(f"{BOLD}cuda0{RESET}", styled)
            self.assertIn(f"{ACCENT}======>", styled)
            self.assertIn(f"{TRUECOLOR['secondary']}  123 MB/s{RESET}", styled)
            for cols in (12, 49, 70, 90, 150):
                with mock.patch.object(self.out, "fileno", return_value=1), \
                        mock.patch("os.get_terminal_size", return_value=os.terminal_size((cols, 40))):
                    painted, = bars._fitted()
                    with mock.patch.dict(os.environ, {"NO_COLOR": "1"}):
                        plain, = bars._fitted()
                    self.assertLess(len(plain), cols)
                    self.assertEqual(strip_sgr(painted), plain)
                    self.assertNotIn("\x1b", plain)
                    self.assertEqual(painted.count("\x1b["), 2 * painted.count(RESET))

    def test_load_output_uses_its_own_destination(self):
        from serve.engine.progress import LoadBars
        out = io.StringIO()
        bars = LoadBars(out)
        bars.set_share("ram", 1 << 30, 1 << 30)
        bars.update("weights", 1 << 30, 1 << 30)
        bars.set_kv("cuda0", 1 << 30, 1024)
        bars.finish()
        self.assertIn("ram=1.0GiB", out.getvalue())
        self.assertIn("tokens=1024", out.getvalue())
        self.assertNotIn("\x1b", out.getvalue())

    def test_loaded_colors_complete_destination_names(self):
        from serve.engine.progress import LoadBars
        from serve.util.logbuf import ANSI
        bars = LoadBars()
        bars.set_share("cuda0", 0, 2 << 30)
        bars.set_share("n-gram table", 0, 3 << 30)
        bars.set_total(5 << 30)
        bars.update("weights", 5 << 30, 5 << 30)
        bars.finish()
        output = self.out.getvalue()
        self.assertIn(f"{GRAY}cuda0={RESET}2.0GiB {GRAY}n-gram table={RESET}3.0GiB", output)
        self.assertIn("cuda0=2.0GiB n-gram table=3.0GiB", ANSI.sub("", output))

    def test_settings_keys_keep_values_and_spacing_intact(self):
        from serve.config import model_line
        from serve.util.logbuf import ANSI
        line = model_line("Model", 7, ["disk-cache=0MiB", "top_p=0.95", "alias=s1", "flag"])
        self.assertEqual(ANSI.sub("", line), "[server] Model   disk-cache=0MiB top_p=0.95 alias=s1 flag")
        self.assertTrue(line.endswith(f"{GRAY}disk-cache={RESET}0MiB {GRAY}top_p={RESET}0.95 "
                                      f"{GRAY}alias={RESET}s1 flag"))

    def test_result_color_follows_the_displayed_outcome(self):
        from serve.service_core import done_line
        from serve.util.logbuf import ANSI, ColorStream, LogBuffer, TeeStream
        logs = LogBuffer()
        stream = TeeStream(ColorStream.wrap(self.out), logs, "srv")
        for reason, cancelled, end, code in [
            ("stop", False, "stop", GREEN), ("length", False, "length", YELLOW),
            ("error", False, "error", RED), ("stop", True, "cancelled", BOLD),
            ("disconnect", False, "disconnect", BOLD), ("cancel", False, "cancelled", BOLD),
        ]:
            args = (0, 100, 20, reason, cancelled, None, None, 21.0)
            line = done_line(*args, color=True)
            self.assertEqual(ANSI.sub("", line), done_line(*args))
            self.assertIn(f"{BOLD}s1{RESET} {code}done{RESET}  {GRAY}pp={RESET}100/0c", line)
            self.assertIn(f"{GRAY}tg={RESET}20 {BOLD}21.0t/s{RESET}  {GRAY}end={RESET}{code}{end}{RESET}", line)
            stream.write(line + "\n")
            self.assertEqual(logs.since()[0][-1]["msg"], done_line(*args).removeprefix("[server] "))

    def test_dumb_terminal(self):
        from serve.util.logbuf import ColorStream
        os.environ["TERM"] = "dumb"
        self.assertIs(ColorStream.wrap(self.out), self.out)
        self.assertEqual(tagged("ready", "url"), "[server] ready    url")


if __name__ == "__main__":
    unittest.main()
