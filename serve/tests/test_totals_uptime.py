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
from serve.totals import TOTALS_KEYS, totals_write_file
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

    def test_totals_recover_after_access_denied(self):
        service = self.service
        with service.status_lock:
            with patch("serve.totals.os.replace", side_effect=PermissionError("file in use")) as replace, \
                    patch("serve.service_core.print") as warning:
                for count in (13, 14):
                    service.requests_done = count
                    service._save_totals()
                self.assertEqual(replace.call_count, 2)
                warning.assert_called_once()
            self.assertEqual(json.loads(self.saved_path.read_text())["requests"], 12)
            self.assertEqual(list(self.saved_path.parent.glob("*.tmp")), [])
            service.requests_done = 15
            service._save_totals()
            self.assertEqual(json.loads(self.saved_path.read_text())["requests"], 15)

    def test_totals_still_stop_on_disk_error(self):
        with self.service.status_lock, patch("serve.totals.os.replace", side_effect=OSError("disk full")) as replace:
            self.service._save_totals()
            self.service._save_totals()
            replace.assert_called_once()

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
        self.assertEqual({k: 0 for k in TOTALS_KEYS}, {k: metrics["totals"].get(k) for k in TOTALS_KEYS},
                         "a closed window still carries every counter, so the next request has one to add to")
        self.assertGreaterEqual(metrics["totals"]["since"], reset_start)
        self.assertEqual(json.loads(self.saved_path.read_text(encoding="utf-8"))["since"], metrics["totals"]["since"])
        self.assertEqual(self.request("/v1/status")["started"], self.started)
        self.assertEqual(metrics["started"], self.started)

    def test_saved_totals_do_not_make_a_new_engine_idle(self):
        self.assertEqual(self.service.unload(idle_for=720), "busy")
        self.assertEqual(self.engine.unloads, 0)
