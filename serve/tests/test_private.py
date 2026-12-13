"""--private: no request or reply text in the monitor, the status views or the log; off, they are as before."""
import contextlib
import io
import json
import shutil
import socket
import subprocess
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

from serve.api.documents import _logged, sources
from serve.config import build_parser, parse_settings
from serve.engine.image_source import ImageSources
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate, Event, ToolCall
from serve.handler import Server, api_origin_script, serve
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
KEY = "k3y"
ASKED = "violet-harbor-4417"                    # in the prompt
SAID = "amber-lantern-9023"                     # in the answer
TOOL = "plum_ledger_5518"                       # the offered and called tool's name
SCRIPT = (f"</think>\n\nThe note says {SAID}, so I file it.\n<tool_call>\n<function={TOOL}>\n<parameter=entry>\n"
          f"{SAID}\n</parameter>\n</function>\n</tool_call>")
VIEWS = ("/status", "/metrics", "/v1/status", "/slots", "/health", "/v1/models", "/props")
NODE = shutil.which("node")
# topbar.js in node over the page the server sent (its <html> tag, on stdin): the bar's nav before the first state event
# and after one
TOPBAR = r"""
const fs = require("fs"), vm = require("vm");
const page = fs.readFileSync(0, "utf8"), tag = page.match(/<html\b[^>]*>/)[0];
const off = /\sdata-requests="off"/.test(tag);
const bar = { innerHTML: "", addEventListener() {}, contains: () => false };
const ctx = { console, CSS: { escape: x => x }, BTLock: { key: () => "" },
  BTI18N: { t: k => k === "topbar.requests" ? "Requests" : k, onChange() {} },
  document: { documentElement: { dataset: off ? { requests: "off" } : {} }, addEventListener() {}, activeElement: null } };
vm.runInNewContext(fs.readFileSync(process.argv.at(-1), "utf8") + "\nglobalThis.BTBar = BTBar;", ctx);
ctx.BTBar.init(bar, "console");
const before = bar.innerHTML;
ctx.BTBar.update({ live: { state: "idle", slots: {} }, engine: {}, models: [] });
process.stdout.write(JSON.stringify({ before, after: bar.innerHTML }));
"""


class Run:
    """A served mock model, one chat request with a tool, and every view polled while it runs."""

    def __init__(self, private: bool, stream: bool = False):
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, SCRIPT, max_context=8192, delay_s=0.01), tok,
                           ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.svc.api_key, self.svc.private = KEY, private
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.seen: list[str] = []               # the bodies of every view, polled and after
        self.status: list[dict] = []            # /status while the request ran
        out, err = io.StringIO(), io.StringIO()
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                self.reply = self._run(stream)
                self.after = {path: self.call(path) for path in ("/api/monitor", "/api-monitor", "/api/logs", "")}
                self.after["/api/monitor/clear"] = self.call("/api/monitor/clear", b"{}")
        finally:
            self.httpd.shutdown()
            self.httpd.server_close()
        self.log = out.getvalue() + err.getvalue()

    def call(self, path: str, data: bytes | None = None) -> tuple[int, str]:
        req = urllib.request.Request(self.base + path, data=data, headers={
            "Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.read().decode()

    def _poll(self, done: threading.Event) -> None:
        while not done.wait(0.02):
            for path in VIEWS:
                code, body = self.call(path)
                self.seen.append(body)
                if path == "/status" and code == 200:
                    self.status.append(json.loads(body))

    def _run(self, stream: bool) -> str:
        body = {"model": "basalt", "stream": stream, "max_tokens": 400,
                "messages": [{"role": "user", "content": f"File this note: {ASKED}"}],
                "tools": [{"type": "function", "function": {
                    "name": TOOL, "description": "files a note",
                    "parameters": {"type": "object", "properties": {"entry": {"type": "string"}}}}}]}
        done = threading.Event()
        poller = threading.Thread(target=self._poll, args=(done,))
        poller.start()
        try:
            return self.call("/v1/chat/completions", json.dumps(body).encode())[1]
        finally:
            done.set()
            poller.join()


def page(private: bool) -> str:
    """The console page a served mock model sends, with or without --private."""
    tok = ByteTokenizer()
    svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
    svc.private = private
    httpd = serve(svc, port=0)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{httpd.server_address[1]}/", timeout=30) as r:
            return r.read().decode()
    finally:
        httpd.shutdown()
        httpd.server_close()


class PrivateOffTest(unittest.TestCase):
    def test_the_monitor_and_the_status_show_the_text(self):
        served = Run(private=False)
        self.assertIn(SAID, served.reply)
        self.assertTrue(any(SAID in (s.get("tail") or "") for s in served.status))
        code, body = served.after["/api/monitor"]
        self.assertEqual(code, 200)
        (rec,) = json.loads(body)["requests"]
        self.assertEqual(served.after["/api-monitor"][0], 200)
        self.assertEqual(json.loads(served.after["/api/monitor/clear"][1]), {"remaining": 0})
        self.assertEqual(rec["path"], "/v1/chat/completions")

    def test_the_page_is_the_file_as_it_is(self):
        self.assertEqual(page(private=False), (ROOT / "serve/web/index.html").read_text(encoding="utf-8"))


class PrivateOnTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.served, cls.streamed = Run(private=True), Run(private=True, stream=True)

    def test_the_client_gets_its_whole_reply(self):
        self.assertIn(SAID, self.served.reply)
        self.assertIn(TOOL, self.served.reply)

    def test_the_monitor_records_nothing_and_refuses(self):
        for served in (self.served, self.streamed):
            self.assertEqual(list(served.svc.monitor.records), [])
            for path in ("/api/monitor", "/api-monitor", "/api/monitor/clear"):
                code, body = served.after[path]
                self.assertEqual(code, 404, path)
                self.assertIn("--private", json.loads(body)["error"]["message"], path)

    def test_the_page_tells_the_top_bar_the_monitor_is_off(self):
        code, body = self.served.after[""]
        self.assertEqual(code, 200)
        self.assertIn('<html data-requests="off" lang="en"', body)

    def test_no_view_and_no_log_line_carries_the_text(self):
        for served in (self.served, self.streamed):
            self.assertTrue(any(s.get("busy") for s in served.status))
            views = "\n".join(served.seen + [body for _, body in served.after.values()])
            for canary in (ASKED, SAID, TOOL):
                self.assertNotIn(canary, views, canary)
                self.assertNotIn(canary, served.log, canary)

    def test_the_status_keeps_its_figures(self):
        for served in (self.served, self.streamed):
            busy = [s for s in served.status if s.get("busy")]
            self.assertTrue(all(not s.get("tail") and not s.get("tool") for s in busy))
            self.assertTrue(any(isinstance(s.get("generated"), int) and s["generated"] > 0 for s in busy))


@unittest.skipUnless(NODE, "needs node")
class PrivateTopBarTest(unittest.TestCase):
    """The page the server sends decides the top bar's Requests link, before the first state event and after it."""

    def nav(self, page: str) -> dict:
        run = subprocess.run([NODE, "-e", TOPBAR, "--", str(ROOT / "serve/web/topbar.js")], input=page,
                             capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)
        return json.loads(run.stdout)

    def test_the_link_shows_by_default(self):
        for html in self.nav(page(private=False)).values():
            self.assertIn('href="api-monitor" data-view="requests"', html)
            self.assertIn('data-view="console"', html)

    def test_the_link_is_gone_with_private(self):
        for html in self.nav(page(private=True)).values():
            self.assertNotIn('data-view="requests"', html)
            self.assertNotIn("api-monitor", html)
            self.assertIn('data-view="console"', html)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class PrivateSplitPortsTest(unittest.TestCase):
    """--private with --web-port: the page on its own listener still tells the top bar, and neither listener has a
    monitor."""

    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        svc.api_key, svc.private = KEY, True
        api_port, web_port = free_port(), free_port()
        cls.httpd = serve(svc, host="127.0.0.1", port=api_port, web_host="127.0.0.1", web_port=web_port)
        cls.api = SimpleNamespace(base=f"http://127.0.0.1:{api_port}")
        cls.web = SimpleNamespace(base=f"http://127.0.0.1:{web_port}")

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def test_the_page_carries_both_the_mark_and_the_api_origin(self):
        code, body = Run.call(self.web, "/")
        self.assertEqual(code, 200)
        self.assertIn('<html data-requests="off" lang="en"', body)
        self.assertIn(api_origin_script(None, int(self.api.base.rsplit(":", 1)[1])).decode() + "<script", body)

    def test_the_monitor_is_off_on_the_web_listener(self):
        for path, data in (("/api/monitor", None), ("/api-monitor", None), ("/api/monitor/clear", b"{}")):
            code, body = Run.call(self.web, path, data)
            self.assertEqual(code, 404, path)
            self.assertIn("--private", json.loads(body)["error"]["message"], path)
            self.assertEqual(Run.call(self.api, path, data)[0], 404, path)


class PrivateNotesTest(unittest.TestCase):
    def service(self, private: bool) -> Service:
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        svc.private = private
        return svc

    def test_a_tool_call_phase_names_no_tool(self):
        for private, phase in ((False, f"writing a tool call: {TOOL}"), (True, "writing a tool call")):
            svc = self.service(private)
            st = {"busy": True}
            svc._note(1, [Event("tool_start", call=ToolCall(TOOL, {})), Event("content", SAID)], st)
            self.assertEqual(st["phase"], "answering")
            svc._note(2, [Event("tool_start", call=ToolCall(TOOL, {}))], st)
            self.assertEqual(st["phase"], phase)
            self.assertEqual(SAID in str(st), not private)
            self.assertEqual(TOOL in str(st), not private)

    def test_an_engine_refusal_is_logged_without_its_reason(self):
        for private in (False, True):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.service(private)._say_refused(ValueError(f"grammar: tools: {TOOL}: bad schema"))
            self.assertEqual(TOOL in out.getvalue(), not private)
            self.assertIn("[server] error: engine", out.getvalue())

    def test_a_markup_retry_is_logged_without_the_names(self):
        # a call to a tool the request did not offer, inside a code fence the reply left open: no call, retried once
        bad = f"x\n```\n<tool_call>\n<function={TOOL}>\n<parameter=entry>\nx\n</parameter>\n</function>\n</tool_call>"
        good = "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>"
        tools = [{"name": "bash", "parameters": {"properties": {"command": {"type": "string"}}}}]
        for private in (False, True):
            tok = ByteTokenizer()
            svc = Service(MockEngine(tok, [bad, good], max_context=200000), tok,
                          ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
            svc.private = private
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                done = [x for kind, x in svc.run(tok.encode("hi"), False, tools, 2000, {}, threading.Event())
                        if kind == "done"][0]
            self.assertEqual(done["tool_markup_retry"]["reason"], "rejected")
            self.assertIn("tool-call markup that is no call (rejected", out.getvalue())
            self.assertEqual(TOOL in out.getvalue(), not private)

    def test_a_document_name_stays_out_of_the_log(self):
        with sources(ImageSources()):
            self.assertEqual(_logged(ASKED), f' "{ASKED}"')
        with sources(ImageSources(), private=True):
            self.assertEqual(_logged(ASKED), "")
        self.assertEqual(_logged(ASKED), f' "{ASKED}"')

    def test_a_failed_request_logs_its_stack_without_the_message(self):
        server = SimpleNamespace(router=SimpleNamespace(shared=SimpleNamespace(private=True)))
        err = io.StringIO()
        try:
            raise KeyError(ASKED)
        except KeyError:
            with contextlib.redirect_stderr(err):
                Server.handle_error(server, None, ("127.0.0.1", 1))
        self.assertIn("Traceback (most recent call last):", err.getvalue())
        self.assertIn("test_a_failed_request_logs_its_stack_without_the_message", err.getvalue())
        self.assertIn("\nKeyError\n", err.getvalue())
        self.assertNotIn(ASKED, err.getvalue())


class PrivateSettingTest(unittest.TestCase):
    def test_a_server_switch_off_by_default(self):
        self.assertFalse(parse_settings(build_parser(), [])[0].private)
        self.assertTrue(parse_settings(build_parser(), ["--private"])[0].private)

    def test_debug_with_private_stops_the_start(self):
        run = subprocess.run([sys.executable, "-m", "serve.server", "--mock-engine", "--private", "--debug", "--port", "0"],
                             cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(run.returncode, 2)
        self.assertIn("--private", run.stderr)
        self.assertIn("--debug", run.stderr)

    def test_help_and_docs_name_it(self):
        self.assertIn("--private", build_parser().format_help())
        self.assertIn("| `private` | server | switch | off |", (ROOT / "docs/configuration/index.md").read_text())
        self.assertIn("--private", (ROOT / "docs/configuration/private.md").read_text())
        self.assertIn("(configuration/private.md)", (ROOT / "docs/console.md").read_text())


if __name__ == "__main__":
    unittest.main()
