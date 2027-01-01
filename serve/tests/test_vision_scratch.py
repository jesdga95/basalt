"""A server that closes removes its encoder's scratch directory; the next start removes one that a killed server left."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve.engine import vision

SERVER = ("import sys, tempfile; tempfile.tempdir = sys.argv[1]\n"
          "from serve.engine.vision import EngineVision\n"
          "encoder = EngineVision({}); print(encoder.dir, flush=True); sys.stdin.read()")


class VisionScratch(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(directory.cleanup)
        self.temp = Path(directory.name)
        patch = mock.patch.object(tempfile, "tempdir", directory.name)
        patch.start()
        self.addCleanup(patch.stop)

    def server(self) -> tuple[subprocess.Popen, Path]:
        """Another process with an encoder, and its directory with an embedding in it."""
        proc = subprocess.Popen([sys.executable, "-c", SERVER, str(self.temp)], cwd=Path(__file__).parents[2],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.addCleanup(lambda: (proc.kill(), proc.communicate()))
        name = proc.stdout.readline().strip()
        self.assertTrue(name, "the server did not start")
        directory = Path(name)
        (directory / "picture.sve").write_bytes(b"rows")
        return proc, directory

    def left(self) -> list[Path]:
        return sorted(self.temp.iterdir())

    def test_the_next_start_removes_what_a_killed_server_left(self):
        (killed, gone), (_, used) = self.server(), self.server()
        killed.kill()
        killed.communicate()
        self.assertTrue((gone / "picture.sve").exists())
        encoder = vision.EngineVision({})
        self.assertEqual([p for p in self.left() if p.is_dir()], sorted((used, encoder.dir)))     # a running server keeps its own
        self.assertEqual((used / "picture.sve").read_bytes(), b"rows")
        encoder.close()
        self.assertEqual(self.left(), [used, Path(f"{used}.lock")])

    def test_only_its_own_kind_is_removed(self):
        for name in ("basalt-vision-older", "other"):                                      # one without a lock may be in use
            (self.temp / name).mkdir()
            (self.temp / name / "picture.sve").write_bytes(b"rows")
        (self.temp / "other.lock").touch()
        before = self.left()
        vision.EngineVision({}).close()
        self.assertEqual(self.left(), before)

    def test_a_directory_with_an_open_file_goes_later(self):
        killed, directory = self.server()
        killed.kill()
        killed.communicate()
        with open(directory / "picture.sve", "rb"):
            vision.EngineVision({}).close()
            if os.name == "nt":
                self.assertEqual(self.left(), [directory, Path(f"{directory}.lock")])
        vision.EngineVision({}).close()
        self.assertEqual(self.left(), [])

    def test_a_clean_end_with_an_open_file_is_finished_by_the_next_start(self):
        encoder = vision.EngineVision({})
        (encoder.dir / "picture.sve").write_bytes(b"rows")
        with open(encoder.dir / "picture.sve", "rb"):
            encoder.close()
        vision.EngineVision({}).close()
        self.assertEqual(self.left(), [])

    def test_where_files_cannot_be_locked_a_clean_end_leaves_nothing(self):
        with mock.patch("msvcrt.locking" if os.name == "nt" else "fcntl.flock", side_effect=OSError):
            vision.EngineVision({}).close()
        self.assertEqual(self.left(), [])

    def test_a_directory_that_vanished_is_made_anew_and_kept(self):
        encoder = vision.EngineVision({})
        encoder.dir.rmdir()
        directory = encoder._ensure_workdir()
        vision.EngineVision({}).close()
        self.assertEqual(self.left(), [directory, Path(f"{directory}.lock")])
        encoder.close()
        encoder.close()
        self.assertEqual(self.left(), [])


if __name__ == "__main__":
    unittest.main()
