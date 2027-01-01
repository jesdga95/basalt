"""A resumed pack whose origin sends a 206 with an unknown total: the range is read again whole."""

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
    last_byte = len(BODY) - 1         # where the range's Content-Range says this part ends
    with_length = True                 # whether the 206 carries a Content-Length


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
            return self._body(BODY)      # the retry asks for the whole part
        UnknownHF.ranges.append(header)
        start = int(header[len("bytes="):].split("-", 1)[0])
        rest = BODY[start:UnknownHF.last_byte + 1]
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{UnknownHF.last_byte}/*")
        self._validators()
        if UnknownHF.with_length:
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
        UnknownHF.last_byte = len(BODY) - 1
        UnknownHF.with_length = True
        UnknownHF.ranges = []

    def _seed_part(self, tmp):
        part = Path(tmp) / "Unknown-Model.basalt.part"
        part.write_bytes(BODY[:SEED])
        pack_download._save_meta(part, pack_download._source_url("x/Unknown-Basalt", "Unknown-Model.basalt"),
                                 FakeHF.etag)
        return part

    def test_a_truncated_206_with_an_unknown_total_is_read_again_whole(self):
        UnknownHF.sent = 400
        mgr = pack_download.Manager()
        with tempfile.TemporaryDirectory() as tmp:
            part = self._seed_part(tmp)
            mgr.start("Unknown-Model", "x/Unknown-Basalt", tmp)
            rec = wait_state(mgr, "Unknown-Model", ("done", "failed"))
            self.assertEqual(rec["state"], "done", rec)
            self.assertEqual((Path(tmp) / "Unknown-Model.basalt").read_bytes(), BODY)
            self.assertFalse(part.exists())
            self.assertEqual(UnknownHF.ranges, ["bytes=100-"])

    def test_a_complete_206_with_an_unknown_total_is_read_again_whole(self):
        mgr = pack_download.Manager()
        with tempfile.TemporaryDirectory() as tmp:
            part = self._seed_part(tmp)
            mgr.start("Unknown-Model", "x/Unknown-Basalt", tmp)
            rec = wait_state(mgr, "Unknown-Model", ("done", "failed"))
            self.assertEqual(rec["state"], "done", rec)
            self.assertEqual((Path(tmp) / "Unknown-Model.basalt").read_bytes(), BODY)
            self.assertFalse(part.exists())
            self.assertEqual(UnknownHF.ranges, ["bytes=100-"])

    def test_a_206_ending_before_the_file_is_read_again_whole(self):
        # a Content-Length only says how long this range is, not whether it reaches the end of the file
        for with_length in (True, False):
            with self.subTest(with_length=with_length):
                UnknownHF.last_byte = 499
                UnknownHF.sent = len(BODY) - SEED
                UnknownHF.with_length = with_length
                UnknownHF.ranges = []
                mgr = pack_download.Manager()
                with tempfile.TemporaryDirectory() as tmp:
                    part = self._seed_part(tmp)
                    mgr.start("Unknown-Model", "x/Unknown-Basalt", tmp)
                    rec = wait_state(mgr, "Unknown-Model", ("done", "failed"))
                    self.assertEqual(rec["state"], "done", rec)
                    self.assertEqual((Path(tmp) / "Unknown-Model.basalt").read_bytes(), BODY)
                    self.assertFalse(part.exists())
                    self.assertEqual(UnknownHF.ranges, ["bytes=100-"])
