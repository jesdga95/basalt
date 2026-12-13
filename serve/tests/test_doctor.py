"""The Python half of `basalt doctor`: the locked packages, the model files and the port, one line per problem."""
from __future__ import annotations

import contextlib
import io
import json
import os
import socket
import tempfile
import unittest
from pathlib import Path

from serve import ROOT, doctor
import serve.server  # noqa: F401  # imported before a test captures stderr: it enables faulthandler on the real one


def run(argv: list[str]) -> tuple[int, list[str]]:
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        code = doctor.main(argv)
    return code, err.getvalue().splitlines()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Lock(unittest.TestCase):
    def test_the_projects_own_dependencies_with_their_versions(self):
        wanted = doctor.locked_versions((ROOT / "uv.lock").read_text(encoding="utf-8"))
        self.assertIn("numpy", wanted)
        self.assertRegex(wanted["numpy"], r"^\d+\.\d+")
        self.assertNotIn("pytest", wanted)          # the test group is not the server's

    def test_every_locked_package_is_pinned_in_pyproject(self):
        import tomllib
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        pins = dict(d.split("==") for d in (d.split()[0] for d in project["dependencies"]))
        wanted = doctor.locked_versions((ROOT / "uv.lock").read_text(encoding="utf-8"))
        self.assertEqual(pins, wanted)

    def test_a_lock_without_the_project(self):
        with self.assertRaises(ValueError):
            doctor.locked_versions('version = 1\n[[package]]\nname = "numpy"\nversion = "2.0"\n')


class Packages(unittest.TestCase):
    WANTED = {"numpy": "2.5.3", "pillow": "12.3.0", "regex": "2026.9.10"}

    def test_all_there(self):
        self.assertIsNone(doctor.package_problem(self.WANTED, self.WANTED.get))

    def test_missing_and_other_versions_in_one_line_with_the_fix(self):
        have = {"numpy": "2.4.0", "regex": "2026.9.10"}
        line = doctor.package_problem(self.WANTED, have.get)
        self.assertIn("lacks pillow", line)
        self.assertIn("has numpy 2.4.0 (uv.lock: 2.5.3)", line)
        self.assertIn("uv sync", line)
        self.assertNotIn("regex", line)
        self.assertNotIn("\n", line)


class Settings(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.here = Path(self.dir.name)
        self.model = self.here / "m.basalt"
        self.model.write_bytes(b"x")
        self.engine = self.here / "basalt"
        self.engine.write_bytes(b"")

    def args(self, *more: str) -> list[str]:
        return ["--tag", "basalt doctor", "--engine-bin", str(self.engine), *more]

    def test_healthy(self):
        port = free_port()
        code, lines = run(self.args("--model", str(self.model), "--port", str(port)))
        self.assertEqual(code, 0, lines)
        self.assertIn(f"basalt doctor: model: {self.model}", lines)
        self.assertIn(f"basalt doctor: port {port} on 127.0.0.1 is free", lines)

    def test_quiet_says_nothing_when_healthy(self):
        code, lines = run(self.args("--quiet", "--model", str(self.model), "--port", str(free_port())))
        self.assertEqual((code, lines), (0, []))

    def test_busy_port(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            s.listen()
            port = s.getsockname()[1]
            code, lines = run(self.args("--quiet", "--model", str(self.model), "--port", str(port)))
        self.assertEqual(code, doctor.PROBLEMS)
        self.assertEqual(len(lines), 1, lines)
        self.assertRegex(lines[0], rf"^basalt doctor: error: port {port} on 127\.0\.0\.1 is not free .*--port N$")

    def test_a_config_model_that_is_missing(self):
        cfg = self.here / "basalt_config.json"
        cfg.write_text(json.dumps({"version": 2, "models": [{"model": "gone.basalt", "alias": "q"}],
                                   "server": {"port": free_port()}}))
        code, lines = run(self.args("--quiet", "--config", str(cfg)))
        self.assertEqual(code, doctor.PROBLEMS)
        self.assertEqual(len(lines), 1, lines)
        self.assertIn("basalt doctor: error: model 'q': file not found: ", lines[0])
        self.assertIn(os.path.join(self.dir.name, "gone.basalt"), lines[0])

    def test_a_missing_model_names_the_fix(self):
        code, lines = run(self.args("--quiet", "--model", str(self.here / "gone.basalt"), "--port", str(free_port())))
        self.assertEqual(code, doctor.PROBLEMS)
        self.assertEqual(lines, [f"basalt doctor: error: model: file not found: {self.here / 'gone.basalt'} (--model): "
                                 "give the path of an existing .basalt model file"])

    def test_a_missing_config(self):
        code, lines = run(self.args("--quiet", "--config", str(self.here / "none.json")))
        self.assertEqual(code, doctor.PROBLEMS)
        self.assertEqual(lines, [f"basalt doctor: error: config file not found: {self.here / 'none.json'} (--config): "
                                 "give the path of your basalt_config.json"])

    def test_a_config_that_does_not_parse(self):
        cfg = self.here / "basalt_config.json"
        cfg.write_text("{")
        code, lines = run(self.args("--quiet", "--config", str(cfg)))
        self.assertEqual(code, doctor.PROBLEMS)
        self.assertTrue(lines[0].startswith("basalt doctor: error: --config: not valid JSON"), lines)


if __name__ == "__main__":
    unittest.main()
