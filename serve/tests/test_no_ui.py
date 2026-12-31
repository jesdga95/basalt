"""Tests for --no-ui (issue #347): API-only listener with web UI routes disabled."""
from __future__ import annotations

import http.client
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from serve.config import build_parser, model_settings  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.server import check_web_listener  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

TEMPLATE = ROOT / "serve" / "chat_template.jinja"


def _request(port: int, path: str, method: str = "GET"):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request(method, path)
        resp = conn.getresponse()
        body = resp.read()
        return resp.status, body
    finally:
        conn.close()


class NoUiTests(unittest.TestCase):
    def test_cli_flag_parses(self):
        a = build_parser().parse_args(["--no-ui"])
        self.assertTrue(a.no_ui)
        self.assertEqual(check_web_listener(a), "127.0.0.1")

    def test_config_json_parses(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "cfg.json"
            model = Path(tmp) / "m.basalt"
            model.write_bytes(b"")
            cfg.write_text(json.dumps({"version": 2, "server": {"no-ui": True}, "models": [{"model": str(model)}]}), encoding="utf-8")
            settings = model_settings(build_parser(), ["--config", str(cfg)])
            self.assertTrue(settings[0][0].no_ui)

    def test_conflicting_flags_rejected(self):
        for args, needle in (
            (["--no-ui", "--web-port", "8081"], "--web-port"),
            (["--no-ui", "--web-host", "127.0.0.1"], "--web-host"),
            (["--no-ui", "--open"], "--open"),
        ):
            with self.subTest(args=args):
                a = build_parser().parse_args(args)
                with self.assertRaisesRegex(ValueError, needle):
                    check_web_listener(a)

    def test_api_only_server_hides_web_routes(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok", max_context=4096), tok, ChatTemplate.from_file(TEMPLATE))
        httpd = serve(svc, host="127.0.0.1", port=0, no_ui=True)
        port = httpd.server_address[1]
        try:
            self.assertIsNone(getattr(httpd, "web", None))
            self.assertIsNone(getattr(httpd, "ui_state", None))
            for path in ("/", "/web/index.html", "/api/monitor", "/status"):
                with self.subTest(web_path=path):
                    status, _ = _request(port, path)
                    self.assertEqual(status, 404)
            for path in ("/health", "/v1/models", "/metrics"):
                with self.subTest(api_path=path):
                    status, _ = _request(port, path)
                    self.assertEqual(status, 200)
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
