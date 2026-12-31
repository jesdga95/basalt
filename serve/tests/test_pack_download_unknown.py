"""A resumed pack whose origin sends a 206 with an unknown total: its Content-Length is the rest of the part."""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from serve import pack_download  # noqa: E402
from serve.tests.test_pack_download import FakeHF, FakeHandler, wait_state  # noqa: E402

BODY = b"u" * 1000
SEED = 100


class UnknownHF(FakeHF):
    sent = len(BODY) - SEED            # how much of the rest the origin writes before closing


class UnknownHandler(FakeHandler):
    def do_GET(self):
        if self.path.startswith("/api/models/x/Unknown-Basalt/tree/main"):
            return self._json([{"type": "file", "path": "Unknown-Model.basalt"}])
        if self.path.startswith("/x/Unknown-Basalt/resolve/main/"):
            return self._unknown_range()
        return super().do_GET()

    def _unknown_range(self):
        header = self.headers.get("Range")
        if not header or not header.startswith("bytes="):
            return self.send_error(400)
        start = int(header[len("bytes="):].split("-", 1)[0])
        rest = BODY[start:]
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{len(BODY) - 1}/*")
        self._validators()
        self.send_header("Content-Length", str(len(rest)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        try:
            self.wfile.write(rest[:UnknownHF.sent])
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


class UnknownTotalOrigin(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = UnknownHF(("127.0.0.1", 0), UnknownHandler)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.base = "http://127.0.0.1:" + str(cls.server.server_address[1])
        cls.previous = os.environ.get("BASALT_HF_BASE")
        os.environ["BASALT_HF_BASE"] = cls.base

    @classmethod
    def tearDownClass(cls):
        if cls.previous is None:
            os.environ.pop("BASALT_HF_BASE", None)
        else:
            os.environ["BASALT_HF_BASE"] = cls.previous
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        FakeHF.etag = '"pack-v1"'
        FakeHF.last_modified = ""
        UnknownHF.sent = len(BODY) - SEED

    def _seed_part(self, tmp):
        part = Path(tmp) / "Unknown-Model.basalt.part"
        part.write_bytes(BODY[:SEED])
        pack_download._save_meta(part, pack_download._source_url("x/Unknown-Basalt", "Unknown-Model.basalt"),
                                 FakeHF.etag)
        return part

    def test_a_truncated_206_with_an_unknown_total_is_not_promoted(self):
        UnknownHF.sent = 400
        mgr = pack_download.Manager()
        with tempfile.TemporaryDirectory() as tmp:
            part = self._seed_part(tmp)
            mgr.start("Unknown-Model", "x/Unknown-Basalt", tmp)
            rec = wait_state(mgr, "Unknown-Model", ("done", "failed"))
            self.assertEqual(rec["state"], "failed", rec)
            self.assertIn("ended at 500 of 1000", rec["error"] or "")
            self.assertFalse((Path(tmp) / "Unknown-Model.basalt").exists())
            self.assertEqual(part.read_bytes(), BODY[:500])

    def test_a_complete_206_with_an_unknown_total_is_promoted(self):
        mgr = pack_download.Manager()
        with tempfile.TemporaryDirectory() as tmp:
            part = self._seed_part(tmp)
            mgr.start("Unknown-Model", "x/Unknown-Basalt", tmp)
            rec = wait_state(mgr, "Unknown-Model", ("done", "failed"))
            self.assertEqual(rec["state"], "done", rec)
            self.assertEqual((Path(tmp) / "Unknown-Model.basalt").read_bytes(), BODY)
            self.assertFalse(part.exists())
