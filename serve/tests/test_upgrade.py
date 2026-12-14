"""Upgrades from a GitHub release: the check, the archive, the swap and what makes it refuse or roll back."""
from __future__ import annotations

import http.server
import io
import json
import os
import tarfile
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve import upgrade

OLD = "v0.7.3"
NEW = "v0.9.0"
PLATFORM = upgrade.platform_tag() or "linux-x64"


def make_engine(path: Path, version: str) -> None:
    """A stand-in new or old engine: what it says for --version is all the upgrade reads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\necho basalt {version}\n", encoding="utf-8")
    path.chmod(0o755)


def make_archive(path: Path, tag: str, said: str, kind: str = "tar.gz", payload: bytes = b"") -> bytes:
    """A release archive in the shape tools/package_release.py writes: one top directory, bin/basalt, serve/, data/."""
    top = f"basalt-{tag}-{PLATFORM}"
    files = {
        f"{top}/bin/basalt": f"#!/bin/sh\necho basalt {said}\n".encode(),
        f"{top}/serve/server.py": b"# the server\n",
        f"{top}/serve/web/index.html": b"<!doctype html>\n",
        f"{top}/data/profiles/release.json": b"{}\n",
        f"{top}/README.md": b"release\n",
        f"{top}/payload.bin": payload,
    }
    if kind == "zip":
        import zipfile
        with zipfile.ZipFile(path, "w") as z:
            for name, data in files.items():
                z.writestr(name, data)
    else:
        with tarfile.open(path, "w:gz") as t:
            for name, data in files.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                info.mode = 0o755 if name.endswith("/basalt") else 0o644
                t.addfile(info, io.BytesIO(data))
    return path.read_bytes()


class _Handler(http.server.BaseHTTPRequestHandler):
    """The two routes the upgrade uses: the latest release and the archive, with Range for a resumed download."""

    def log_message(self, *args) -> None:
        pass

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == f"/repos/{upgrade.REPO}/releases/latest":
            self._send(200, json.dumps(self.server.release).encode(), "application/json")
            return
        if self.path.startswith("/dl/"):
            data = self.server.files.get(self.path[len("/dl/"):])
            if data is None:
                self._send(404, b"no archive", "text/plain")
                return
            start = 0
            header = self.headers.get("Range") or ""
            if header.startswith("bytes="):
                self.server.ranges.append(header)
                try:
                    start = int(header[len("bytes="):].split("-")[0])
                except ValueError:
                    start = 0
            body = data[start:]
            self.send_response(206 if start else 200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(body)))
            if start:
                self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
            self.end_headers()
            try:
                for i in range(0, len(body), 8192):
                    self.wfile.write(body[i:i + 8192])
                    if self.server.delay:
                        time.sleep(self.server.delay)
            except (BrokenPipeError, ConnectionResetError):
                return                                     # the client cancelled: a fake server need not care
            return
        self._send(404, b"no route", "text/plain")


class _FakeGitHub(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.files: dict[str, bytes] = {}
        self.release: dict = {}
        self.ranges: list[str] = []
        self.delay = 0.0

    def url(self, name: str) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/dl/{name}"


def publish(api: _FakeGitHub, tag: str, name: str, data: bytes) -> None:
    """One release with one archive for this platform, sized as GitHub reports it."""
    api.files[name] = data
    api.release = {"tag_name": tag, "html_url": "https://example.invalid/notes",
                   "published_at": "2026-12-12T00:00:00Z",
                   "assets": [{"name": name, "size": len(data), "browser_download_url": api.url(name)}]}


def wait_for(manager, states, timeout: float = 30.0) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        snap = manager.snapshot()
        if snap["state"] in states:
            return snap
        time.sleep(0.02)
    raise AssertionError(f"the upgrade stayed {manager.snapshot()}")


class VersionTests(unittest.TestCase):
    def test_key_orders_releases(self):
        self.assertGreater(upgrade.version_key(NEW), upgrade.version_key(OLD))
        self.assertLess(upgrade.version_key("v0.8.0-rc1"), upgrade.version_key("v0.8.0"))
        self.assertEqual(upgrade.version_key("0.7.3"), upgrade.version_key("v0.7.3"))
        self.assertIsNone(upgrade.version_key("nightly"))

    def test_version_is_read_from_the_engine(self):
        with tempfile.TemporaryDirectory() as d:
            engine = Path(d) / "basalt"
            make_engine(engine, OLD)
            self.assertEqual(upgrade.engine_version(engine), OLD)
            self.assertIsNone(upgrade.engine_version(Path(d) / "missing"))

    def test_the_archive_of_this_platform_is_the_one_chosen(self):
        release = {"assets": [{"name": f"basalt-{NEW}-linux-arm64.tar.gz", "size": 1},
                              {"name": f"basalt-{NEW}-{PLATFORM}.zip", "size": 2,
                               "browser_download_url": "https://github.com/x/y"}]}
        asset = upgrade.asset_for(release, NEW, PLATFORM)
        self.assertEqual(asset["kind"], "zip")
        self.assertEqual(asset["size"], 2)
        self.assertIsNone(upgrade.asset_for(release, NEW, "plan9-x64"))


class RestartTests(unittest.TestCase):
    def test_a_bare_interpreter_is_resolved_to_its_path(self):
        with mock.patch.object(sys, "orig_argv", ["python3", "-m", "serve.server", "--port", "8080"]):
            command = upgrade.restart_command()
        self.assertIsNotNone(command)
        program, argv = command
        self.assertTrue(os.path.isabs(program), program)
        self.assertEqual(argv[0], program)
        self.assertEqual(argv[1:], ["-m", "serve.server", "--port", "8080"])

    def test_no_command_is_none(self):
        with mock.patch.object(sys, "orig_argv", []), mock.patch.object(sys, "argv", []):
            self.assertIsNone(upgrade.restart_command())

    def test_a_missing_program_is_kept_as_written(self):
        with mock.patch.object(sys, "orig_argv", ["/nonexistent/basalt-serve", "serve"]):
            program, argv = upgrade.restart_command()
        self.assertEqual(program, "/nonexistent/basalt-serve")
        self.assertEqual(argv, ["/nonexistent/basalt-serve", "serve"])


class UpgradeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = _FakeGitHub()
        cls.api_thread = threading.Thread(target=cls.api.serve_forever, daemon=True)
        cls.api_thread.start()
        cls.base = f"http://127.0.0.1:{cls.api.server_address[1]}"
        cls.env = mock.patch.dict(os.environ, {"BASALT_GITHUB_API": cls.base,
                                               "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"})
        cls.env.start()
        cls.tmp = tempfile.TemporaryDirectory()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.env.stop()
        cls.tmp.cleanup()
        cls.api.shutdown()
        cls.api.server_close()

    def setUp(self) -> None:
        self.api.delay = 0.0
        self.api.ranges.clear()
        self.tree = Path(self.tmp.name) / self._testMethodName
        make_engine(self.tree / "bin" / "basalt", OLD)
        (self.tree / "serve").mkdir(parents=True)
        (self.tree / "serve" / "server.py").write_text("# the server\n", encoding="utf-8")
        (self.tree / "data").mkdir()
        (self.tree / "data" / "profiles").mkdir()
        (self.tree / "data" / "profiles" / "old.json").write_text("{}\n", encoding="utf-8")
        (self.tree / "README.md").write_text("old\n", encoding="utf-8")
        archive = Path(self.tmp.name) / f"basalt-{NEW}-{PLATFORM}.tar.gz"
        data = make_archive(archive, NEW, NEW)
        publish(self.api, NEW, archive.name, data)
        self.manager = upgrade.Manager(self.tree, engine_bin=self.tree / "bin" / "basalt")

    def test_the_check_finds_the_newer_release(self):
        snap = self.manager.check_now()
        self.assertEqual(snap["current"], OLD)
        self.assertEqual(snap["latest"], NEW)
        self.assertTrue(snap["available"])
        self.assertIsNone(snap["reason"])
        self.assertFalse(snap["source_tree"])
        self.assertEqual(snap["asset"]["name"], f"basalt-{NEW}-{PLATFORM}.tar.gz")

    def test_a_download_replaces_the_tree_and_keeps_the_old_one_as_a_backup(self):
        self.manager.check_now()
        self.manager.start()
        snap = wait_for(self.manager, ("restarting", "failed"))
        self.assertEqual(snap["state"], "restarting", snap)
        self.assertTrue(self.manager.restart_requested())
        self.assertEqual(snap["done"], snap["total"])
        self.assertIn(NEW, (self.tree / "bin" / "basalt").read_text(encoding="utf-8"))
        self.assertTrue((self.tree / "serve" / "web" / "index.html").is_file())
        self.assertTrue((self.tree / "data" / "profiles" / "release.json").is_file())
        self.assertFalse((self.tree / "data" / "profiles" / "old.json").exists())
        backups = [p for p in (self.tree / upgrade.UPDATE_DIR).iterdir() if p.name.startswith("backup-")]
        self.assertEqual(len(backups), 1)
        self.assertIn(OLD, (backups[0] / "bin" / "basalt").read_text(encoding="utf-8"))
        self.assertFalse(list((self.tree / upgrade.UPDATE_DIR).glob("*.part")))
        self.assertFalse(list((self.tree / upgrade.UPDATE_DIR).glob("staging-*")))

    def test_the_engine_refuses_a_release_that_says_another_version(self):
        archive = Path(self.tmp.name) / f"basalt-{NEW}-{PLATFORM}.tar.gz"
        data = make_archive(archive, NEW, "v0.9.1")
        publish(self.api, NEW, archive.name, data)
        self.manager.check_now()
        self.manager.start()
        snap = wait_for(self.manager, ("restarting", "failed"))
        self.assertEqual(snap["state"], "failed", snap)
        self.assertIn("v0.9.1", snap["error"])
        self.assertIn(OLD, (self.tree / "bin" / "basalt").read_text(encoding="utf-8"))
        self.assertTrue((self.tree / "data" / "profiles" / "old.json").exists())

    def test_a_source_tree_is_not_swapped(self):
        (self.tree / ".git").mkdir()
        snap = self.manager.check_now()
        self.assertIn("source tree", snap["reason"])
        with self.assertRaises(upgrade.UpgradeError) as caught:
            self.manager.start()
        self.assertEqual(caught.exception.status, 409)

    def test_a_half_download_resumes_with_a_range(self):
        self.manager.check_now()
        asset = self.manager.info["asset"]
        data = self.api.files[asset["name"]]
        part = self.tree / upgrade.UPDATE_DIR / (asset["name"] + ".part")
        part.parent.mkdir(parents=True)
        part.write_bytes(data[:len(data) // 2])
        self.manager.start()
        snap = wait_for(self.manager, ("restarting", "failed"))
        self.assertEqual(snap["state"], "restarting", snap)
        self.assertTrue(self.api.ranges, "the resume did not ask for a range")
        self.assertEqual(snap["done"], len(data))
        self.assertIn(NEW, (self.tree / "bin" / "basalt").read_text(encoding="utf-8"))

    def test_a_cancelled_download_leaves_the_tree_alone(self):
        self.api.delay = 0.005
        archive = Path(self.tmp.name) / f"basalt-{NEW}-{PLATFORM}.tar.gz"
        data = make_archive(archive, NEW, NEW, payload=os.urandom(4 << 20))
        publish(self.api, NEW, archive.name, data)
        self.manager.check_now()
        self.manager.start()
        end = time.time() + 10
        while time.time() < end and self.manager.snapshot()["done"] == 0:
            time.sleep(0.01)
        self.assertTrue(self.manager.cancel())
        snap = wait_for(self.manager, ("idle", "failed"))
        self.assertEqual(snap["state"], "idle", snap)
        self.assertIn(OLD, (self.tree / "bin" / "basalt").read_text(encoding="utf-8"))
        self.assertFalse(list((self.tree / upgrade.UPDATE_DIR).glob("*.part")))

    def test_a_zip_release_installs_the_same_way(self):
        archive = Path(self.tmp.name) / f"basalt-{NEW}-{PLATFORM}.zip"
        data = make_archive(archive, NEW, NEW, kind="zip")
        publish(self.api, NEW, archive.name, data)
        self.manager.check_now()
        self.manager.start()
        snap = wait_for(self.manager, ("restarting", "failed"))
        self.assertEqual(snap["state"], "restarting", snap)
        self.assertIn(NEW, (self.tree / "bin" / "basalt").read_text(encoding="utf-8"))

    def test_a_failed_check_is_reported_and_not_retried_at_once(self):
        self.api.release = {"tag_name": "not-a-version", "assets": []}
        snap = self.manager.check_now()
        self.assertEqual(snap["state"], "failed")
        self.assertIn("not a version", snap["error"])
        self.manager.maybe_check()             # inside the retry window: no second call
        self.assertEqual(self.manager.snapshot()["state"], "failed")

