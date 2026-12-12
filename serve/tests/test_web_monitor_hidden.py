"""--web-monitor off: the Requests page (the API monitor) and its data stop answering, and the page tells the UI to hide the link."""
import json
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve.config import build_parser, load_config_file
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "serve" / "chat_template.jinja"


def _server(hidden: bool):
    tok = ByteTokenizer()
    svc = Service(MockEngine(tok, "ok", max_context=4096), tok, ChatTemplate.from_file(TEMPLATE))
    svc.api_key = "k3y"
    svc.web_monitor = not hidden
    httpd = serve(svc, port=0)
    return svc, httpd


def _get(port, path, key=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}")
    if key:
        req.add_header("Authorization", f"Bearer {key}")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        e.close()
        return e.code, b""


class ParserAndConfig(unittest.TestCase):
    def test_the_default_is_on(self):
        self.assertEqual(build_parser().parse_args([]).web_monitor, "on")

    def test_the_flag_takes_on_or_off(self):
        self.assertEqual(build_parser().parse_args(["--web-monitor", "off"]).web_monitor, "off")
        with self.assertRaises(SystemExit):
            build_parser().parse_args(["--web-monitor", "maybe"])

    def test_a_config_file_can_set_it(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "basalt.json"
            path.write_text(json.dumps({"version": 2, "server": {"web-monitor": "off"},
                                        "models": [{"model": "m.basalt"}]}), encoding="utf-8")
            cfg = load_config_file(str(path), build_parser())
            self.assertIn("--web-monitor", cfg.server_argv)
            self.assertEqual(cfg.server_argv[cfg.server_argv.index("--web-monitor") + 1], "off")


class HiddenMonitor(unittest.TestCase):
    def test_default_serves_the_page_and_its_data(self):
        svc, httpd = _server(False)
        port = httpd.server_address[1]
        try:
            status, body = _get(port, "/api-monitor")
            self.assertEqual(status, 200)
            self.assertNotIn(b"BT_WEB_MONITOR", body)
            self.assertEqual(_get(port, "/api/monitor", "k3y")[0], 200)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_off_hides_the_page_and_the_data(self):
        svc, httpd = _server(True)
        port = httpd.server_address[1]
        try:
            self.assertEqual(_get(port, "/api-monitor")[0], 404)
            self.assertEqual(_get(port, "/api/monitor", "k3y")[0], 404)      # the key does not bring it back
            status, body = _get(port, "/")
            self.assertEqual(status, 200)
            self.assertIn(b"window.BT_WEB_MONITOR = false;", body)           # the page hides the link before its scripts run
            url = f"http://127.0.0.1:{port}/api/monitor/clear"
            req = urllib.request.Request(url, data=b"{}", method="POST",
                                         headers={"Authorization": "Bearer k3y", "Content-Type": "application/json"})
            try:
                urllib.request.urlopen(req, timeout=10)
                self.fail("a hidden monitor's clear endpoint answered")
            except urllib.error.HTTPError as e:
                self.assertEqual(e.code, 404)
                e.close()
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()