"""A saved or reset totals file has its own clock, separate from a running service."""
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from urllib.request import Request, urlopen

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.totals import totals_write_file
from serve.util.text import ByteTokenizer

TEMPLATE = Path(__file__).resolve().parents[1] / "chat_template.jinja"


class UnloadableEngine(MockEngine):
    def __init__(self, tokenizer):
        super().__init__(tokenizer, "Hello.")
        self.unloads = 0

    def alive(self):
        return not self.unloads

    def unload(self):
        self.unloads += 1


class TotalsUptime(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.started = int(time.time()) - 30
        self.saved_since = self.started - 7200
        self.saved_path = Path(temp.name) / "totals.json"
        totals_write_file(self.saved_path, {"since": self.saved_since, "requests": 12, "written": 500})
        tok = ByteTokenizer()
        self.engine = UnloadableEngine(tok)
        with patch("serve.service_core.time.time", return_value=self.started):
            self.service = Service(self.engine, tok, ChatTemplate.from_file(TEMPLATE))
        self.service.totals_path = str(self.saved_path)
        self.service.load_totals()
        httpd = serve(self.service, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def request(self, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = Request(self.base + path, data=data, headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=5) as response:
            return json.load(response)

    def test_loaded_totals_keep_the_counts_and_their_earlier_date(self):
        status = self.request("/v1/status")
        self.assertEqual(status["started"], self.started)
        self.assertGreaterEqual(status["uptime_s"], 30)
        self.assertLess(status["uptime_s"], 7200)
        self.assertEqual(self.request("/v1/models")["data"][0]["created"], self.started)
        metrics = self.request("/metrics")
        self.assertEqual(metrics["started"], self.started)
        self.assertEqual(metrics["totals"]["since"], self.saved_since)
        self.assertEqual(metrics["totals"]["requests"], 12)
        self.assertEqual(metrics["totals"]["written"], 500)
        priced = self.request("/api/pricing", {"cost_input_per_million": 2})["totals"]
        self.assertEqual(priced["since"], self.saved_since)
        self.assertEqual(json.loads(self.saved_path.read_text(encoding="utf-8"))["since"], self.saved_since)

    def test_reset_moves_only_the_totals_clock(self):
        reset_start = int(time.time())
        self.assertEqual(self.request("/api/totals-reset", {})["status"], "reset")
        metrics = self.request("/metrics")
        self.assertEqual(metrics["totals"]["requests"], 0)
        self.assertGreaterEqual(metrics["totals"]["since"], reset_start)
        self.assertEqual(json.loads(self.saved_path.read_text(encoding="utf-8"))["since"], metrics["totals"]["since"])
        self.assertEqual(self.request("/v1/status")["started"], self.started)
        self.assertEqual(metrics["started"], self.started)

    def test_saved_totals_do_not_make_a_new_engine_idle(self):
        self.assertEqual(self.service.unload(idle_for=720), "busy")
        self.assertEqual(self.engine.unloads, 0)
