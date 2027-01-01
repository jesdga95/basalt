"""The Python half of `basalt doctor`: the locked packages, the model files and the ports, one line per problem."""
from __future__ import annotations

import contextlib
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve import ROOT, doctor, handler
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.router import Router
from serve.service import Service
from serve.startup import Registry, Shared
from serve.tests.test_cert import generate_self_signed_cert
from serve.tls import load_tls_context
from serve.util.text import ByteTokenizer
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

    def test_every_locked_package_has_wheels_for_requires_python(self):
        import re
        import tomllib
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
        req = project["requires-python"]
        self.assertEqual(req, lock["requires-python"])
        m = re.fullmatch(r">=3\.(\d+),\s*<3\.(\d+)", req)
        self.assertIsNotNone(m, f"expected bounded requires-python, got {req!r}")
        low, high = int(m.group(1)), int(m.group(2))
        self.assertEqual(low, 12)
        minors = [f"cp3{n}" for n in range(low, high)]
        platforms = ("win_amd64", "win_arm64", r"manylinux.*x86_64", r"manylinux.*aarch64")
        for pkg in lock["package"]:
            wheels = pkg.get("wheels")
            if not wheels:
                continue
            urls = [w["url"] for w in wheels]
            if any(u.endswith("-none-any.whl") for u in urls):
                continue
            for plat in platforms:
                for minor in minors:
                    pat = re.compile(rf"-(?:{minor}-{minor}[^-]*|cp3\d+-abi3)-.*{plat}\.whl$")
                    self.assertTrue(any(pat.search(u) for u in urls),
                                    f"{pkg['name']} {pkg['version']} lacks a {minor} wheel for {plat}")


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

    def test_an_externally_managed_python_takes_other_versions(self):
        have = {"numpy": "2.4.0", "pillow": "12.0.0", "regex": "2026.9.10"}
        self.assertIsNone(doctor.package_problem(self.WANTED, have.get, managed=True))

    def test_an_externally_managed_python_names_the_package_manager(self):
        have = {"numpy": "2.4.0", "regex": "2026.9.10"}
        line = doctor.package_problem(self.WANTED, have.get, managed=True)
        self.assertIn("lacks pillow", line)
        self.assertNotIn("numpy", line)
        self.assertIn("system's package manager", line)
        self.assertNotIn("uv sync", line)

    def test_a_virtual_environment_is_not_externally_managed(self):
        with mock.patch.object(doctor.sys, "prefix", "/somewhere/.venv"), \
             mock.patch.object(doctor.sys, "base_prefix", "/usr"):
            self.assertFalse(doctor.externally_managed())

    def test_the_marker_makes_a_system_python_externally_managed(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(doctor.sys, "base_prefix", doctor.sys.prefix), \
             mock.patch("sysconfig.get_path", return_value=d):
            self.assertFalse(doctor.externally_managed())
            Path(d, "EXTERNALLY-MANAGED").write_text("[externally-managed]\n")
            self.assertTrue(doctor.externally_managed())


class Settings(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.here = Path(self.dir.name)
        self.model = self.here / "m.basalt"
        self.model.write_bytes(b"x")
        self.engine = self.here / "basalt"
        self.engine.write_bytes(b"")
        # the interpreter running the tests is not the one the server runs with: answer the lock's own versions so the
        # environment line does not depend on the machine the suite runs on
        wanted = doctor.locked_versions((ROOT / "uv.lock").read_text(encoding="utf-8"))
        patch = mock.patch.object(doctor, "installed_version", lambda name: wanted.get(name))
        patch.start()
        self.addCleanup(patch.stop)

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

    def test_port_held_by_this_server_is_ok(self):
        self.check_basalt_port()

    def test_serves_basalt_strips_brackets_from_ipv6_host(self):
        seen = []

        class Resp:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def read(self, _):
                return b'{"service": "basalt"}'

        class Opener:
            def open(self, url, timeout=2):
                seen.append(url)
                return Resp()

        with mock.patch("urllib.request.build_opener", return_value=Opener()):
            self.assertTrue(doctor.serves_basalt("[::1]", 8080))
            self.assertTrue(doctor.serves_basalt("::1", 8080))
        self.assertEqual(seen, ["http://[::1]:8080/health", "http://[::1]:8080/health"])

    def test_port_held_by_this_server_ignores_http_proxy(self):
        # urlopen caches its first opener. Exercise the proxy even after other HTTP tests and with NO_PROXY set.
        proxy = "http://127.0.0.1:1"
        with mock.patch.dict(os.environ, {"HTTP_PROXY": proxy, "http_proxy": proxy, "NO_PROXY": "", "no_proxy": ""}), \
                mock.patch("urllib.request._opener", None):
            self.check_basalt_port()

    def check_basalt_port(self):
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import threading

        class Health(BaseHTTPRequestHandler):
            def do_GET(self):
                body = json.dumps({"status": "ok", "service": "basalt"}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):
                pass

        with HTTPServer(("127.0.0.1", 0), Health) as srv:
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            port = srv.server_address[1]
            try:
                self.assertTrue(doctor.serves_basalt("127.0.0.1", port))
                code, lines = run(self.args("--model", str(self.model), "--port", str(port)))
            finally:
                srv.shutdown()
        self.assertEqual(code, 0, lines)
        self.assertIn(f"basalt doctor: port {port} on 127.0.0.1: this server", lines)

    def test_port_held_by_another_http_server_is_a_problem(self):
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import threading

        class Other(BaseHTTPRequestHandler):
            def do_GET(self):
                body = b'{"service": "other"}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):
                pass

        with HTTPServer(("127.0.0.1", 0), Other) as srv:
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            port = srv.server_address[1]
            code, lines = run(self.args("--quiet", "--model", str(self.model), "--port", str(port)))
            srv.shutdown()
        self.assertEqual(code, doctor.PROBLEMS)
        self.assertRegex(lines[0], rf"port {port} on 127\.0\.0\.1 is not free")

    def test_ports_out_of_range(self):
        for flag in ("--port", "--web-port"):
            for value in ("-1", "65536"):
                with self.subTest(flag=flag, value=value):
                    args = ["--port", "0"] if flag == "--web-port" else []
                    code, lines = run(self.args("--quiet", *args, flag, value))
                    self.assertEqual(code, doctor.PROBLEMS)
                    self.assertEqual(lines, [f"basalt doctor: error: {flag} {value} must be between 0 and 65535"])

    def test_zero_port(self):
        self.assertEqual(run(self.args("--quiet", "--port", "0")), (0, []))
        self.assertEqual(run(self.args("--quiet", "--port", str(free_port()), "--web-port", "0")), (0, []))

    def test_ipv6_listeners(self):
        try:
            with socket.socket(socket.AF_INET6) as s:
                s.bind(("::1", 0))
                web = s.getsockname()[1]
        except OSError as e:
            self.skipTest(f"IPv6 loopback unavailable: {e}")
        args = self.args("--quiet", "--host", "::1", "--port", "0", "--web-host", "::1", "--web-port", str(web))
        self.assertEqual(run(args), (0, []))

    def test_invalid_web_listener(self):
        port = str(free_port())
        for option, value, why in (("--web-port", port, "--web-port must differ from --port"),
                                   ("--web-host", "127.0.0.1", "--web-host needs --web-port N")):
            with self.subTest(option=option):
                code, lines = run(self.args("--quiet", "--port", port, option, value))
                self.assertEqual((code, lines), (doctor.PROBLEMS, [f"basalt doctor: error: {why}"]))

    def test_busy_web_port(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            s.listen()
            web = s.getsockname()[1]
            code, lines = run(self.args("--quiet", "--port", str(free_port()), "--web-port", str(web)))
        self.assertEqual(code, doctor.PROBLEMS)
        self.assertEqual(lines, [f"basalt doctor: error: port {web} is in use (--web-port N)"])

    def test_split_ports_from_config_are_released(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            web = s.getsockname()[1]
            port = free_port()
        cfg = self.here / "basalt_config.json"
        cfg.write_text(json.dumps({"version": 2, "models": [{"model": self.model.name}],
                                   "server": {"host": "localhost", "port": port, "web-port": web}}))
        args = self.args("--config", str(cfg))
        code, lines = run(args)
        self.assertEqual(code, 0, lines)
        self.assertIn(f"basalt doctor: port {port} on localhost is free", lines)
        self.assertIn(f"basalt doctor: port {web} on 127.0.0.1 is free", lines)
        self.assertEqual(run(["--quiet", *args]), (0, []))
        for number in (port, web):
            with socket.socket() as s:
                s.bind(("127.0.0.1", number))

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


class JsonReport(Settings):
    MACHINE = {"driver": {"name": "610.57.04", "cuda": "13.3"}, "gpus": [], "cuda": {"cublas": None},
               "ram": {"total_mib": 1, "available_mib": 1},
               "checks": [{"id": "ram", "status": "warn", "message": "low"}]}
    HEALTHY_DISK_BYTES = 2 * doctor.DISK_WARN_BYTES
    LOW_DISK_BYTES = doctor.DISK_WARN_BYTES - 1

    @staticmethod
    def disk_usage(free_bytes: int):
        usage = mock.Mock(free=free_bytes, total=1 << 40)
        return mock.patch.object(doctor.shutil, "disk_usage", return_value=usage)

    def report(self, *more: str) -> tuple[int, dict, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = doctor.main(self.args("--json", "--machine", json.dumps(self.MACHINE), *more))
        return code, json.loads(out.getvalue()), err.getvalue()

    def test_healthy_report_keeps_the_machines_facts_and_adds_ours(self):
        with self.disk_usage(self.HEALTHY_DISK_BYTES):
            code, doc, err = self.report("--model", str(self.model), "--port", str(free_port()))
        self.assertEqual((code, doc["ok"], err), (0, True, ""))
        self.assertEqual((doc["schema"], doc["driver"], doc["ram"]), (1, self.MACHINE["driver"], self.MACHINE["ram"]))
        status = {c["id"]: c["status"] for c in doc["checks"]}
        self.assertEqual(status, {"ram": "warn", "python": "ok", "model": "ok", "port": "ok", "disk": "ok"})
        self.assertEqual(doc["disk"]["path"], str(self.here.resolve()))
        self.assertEqual(doc["disk"]["free_bytes"], self.HEALTHY_DISK_BYTES)

    def test_a_problem_fails_the_report_and_the_exit_code(self):
        code, doc, _ = self.report("--model", str(self.here / "gone.basalt"), "--port", str(free_port()))
        self.assertEqual((code, doc["ok"]), (doctor.PROBLEMS, False))
        self.assertEqual([c["id"] for c in doc["checks"] if c["status"] == "fail"], ["model"])

    def test_split_listener_has_a_separate_json_check(self):
        with socket.socket() as web_socket:
            web_socket.bind(("127.0.0.1", 0))
            web = web_socket.getsockname()[1]
            api = free_port()
        code, doc, err = self.report("--port", str(api), "--web-port", str(web))
        self.assertEqual((code, doc["ok"], err), (0, True, ""))
        checks = {c["id"]: c["status"] for c in doc["checks"]}
        self.assertEqual((checks["port"], checks["web_port"]), ("ok", "ok"))

    def test_split_listener_failures_are_reported_in_json(self):
        with socket.socket() as web_socket:
            web_socket.bind(("127.0.0.1", 0))
            web_socket.listen()
            web = web_socket.getsockname()[1]
            api = str(free_port())
            cases = [(["--web-port", api], "--web-port must differ from --port"),
                     (["--web-host", "127.0.0.1"], "--web-host needs --web-port N"),
                     (["--web-port", str(web)], f"port {web} is in use (--web-port N)")]
            for opts, reason in cases:
                with self.subTest(opts=opts):
                    code, doc, err = self.report("--port", api, *opts)
                    self.assertEqual((code, doc["ok"], err), (doctor.PROBLEMS, False, ""))
                    self.assertEqual([c for c in doc["checks"] if c["status"] == "fail"],
                                     [{"id": "web_port", "status": "fail", "message": reason}])

    def test_models_dir_names_the_disk_before_any_model_exists(self):
        folder = self.here / "not" / "yet"
        code, doc, _ = self.report("--models-dir", str(folder), "--model", str(self.model), "--port", str(free_port()))
        self.assertEqual(code, 0)
        self.assertEqual(doc["disk"]["path"], str(folder))

    def test_low_free_space_is_a_warning(self):
        with self.disk_usage(self.LOW_DISK_BYTES):
            code, doc, _ = self.report("--model", str(self.model), "--port", str(free_port()))
        self.assertEqual(code, 0)
        self.assertEqual({c["id"]: c["status"] for c in doc["checks"]}["disk"], "warn")

    def test_text_and_json_say_the_same(self):
        prefixes = {"ok": "basalt doctor: ", "warn": "basalt doctor: warning: "}
        cases = ((self.HEALTHY_DISK_BYTES, "ok"), (self.LOW_DISK_BYTES, "warn"))
        for free_bytes, status in cases:
            with self.subTest(disk=status), self.disk_usage(free_bytes):
                args = ("--model", str(self.model), "--port", str(free_port()))
                report_code, doc, err = self.report(*args)
                code, lines = run(self.args(*args))
                self.assertEqual((report_code, code, err), (0, 0, ""))
                checks = [check for check in doc["checks"] if check["id"] != "ram"]
                self.assertEqual({check["id"]: check["status"] for check in checks}["disk"], status)
                self.assertEqual([prefixes[check["status"]] + check["message"] for check in checks], lines)

    def test_a_warning_is_a_warning_line_and_no_failure(self):
        with self.disk_usage(self.LOW_DISK_BYTES):
            code, lines = run(self.args("--model", str(self.model), "--port", str(free_port())))
        self.assertEqual(code, 0)
        self.assertTrue(lines[-1].startswith("basalt doctor: warning: disk: "), lines)


class TlsSettings(unittest.TestCase):
    """--tls* through the settings checks: a pair that loads, and flags that cannot work."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.here = Path(self.dir.name)
        self.model = self.here / "m.basalt"
        self.model.write_bytes(b"x")
        self.engine = self.here / "basalt"
        self.engine.write_bytes(b"")

    def args(self, *more: str) -> list[str]:
        return ["--tag", "basalt doctor", "--engine-bin", str(self.engine),
                "--model", str(self.model), "--port", str(free_port()), *more]

    def settings(self, *more: str) -> list:
        return doctor.settings_checks(["--engine-bin", str(self.engine), "--model", str(self.model),
                                       "--port", str(free_port()), *more])

    def test_a_pair_that_loads_passes(self):
        cert, key = generate_self_signed_cert()
        cert_path, key_path = self.here / "cert.pem", self.here / "key.pem"
        cert_path.write_bytes(cert)
        key_path.write_bytes(key)
        flags = ("--tls", "on", "--tls-cert", str(cert_path), "--tls-key", str(key_path))
        with mock.patch.object(doctor, "environment_problems", return_value=[]):
            self.assertEqual([c for c in self.settings(*flags) if c[0] == "tls"],
                             [("tls", True, f"tls: {cert_path}")])
            code, lines = run(self.args(*flags))
        self.assertEqual(code, 0, lines)
        self.assertIn(f"basalt doctor: tls: {cert_path}", lines)

    def test_tls_flags_that_cannot_work_fail_the_check(self):
        cert, key = generate_self_signed_cert()
        cert_path, key_path = self.here / "cert.pem", self.here / "key.pem"
        cert_path.write_bytes(cert)
        key_path.write_bytes(key)
        _, other_key = generate_self_signed_cert()
        other = self.here / "other.key"
        other.write_bytes(other_key)
        gone = self.here / "gone.pem"
        cases = (
            (("--tls", "on"), "--tls on needs --tls-cert FILE and --tls-key FILE"),
            (("--tls-cert", str(gone), "--tls-key", str(key_path)), "--tls-cert: file not found"),
            (("--tls-cert", str(cert_path), "--tls-key", str(gone)), "--tls-key: file not found"),
            (("--tls", "on", "--tls-cert", str(cert_path), "--tls-key", str(other)), "--tls-cert / --tls-key:"),
        )
        for flags, why in cases:
            with self.subTest(flags=flags):
                checks = [c for c in self.settings(*flags) if c[0] == "tls"]
                self.assertEqual([c[0] for c in checks], ["tls"])
                self.assertFalse(checks[0][1])
                self.assertIn(why, checks[0][2])
                with mock.patch.object(doctor, "environment_problems", return_value=[]):
                    code, lines = run(self.args("--quiet", *flags))
                self.assertEqual(code, doctor.PROBLEMS)
                self.assertEqual(lines, [f"basalt doctor: error: {checks[0][2]}"])

    def test_tls_off_emits_no_tls_check(self):
        for flags in ((), ("--tls", "off"), ("--tls", "off", "--tls-cert", str(self.here / "x.pem"))):
            with self.subTest(flags=flags):
                self.assertEqual(sorted(c[0] for c in self.settings(*flags)), ["model", "port"])

    def test_missing_ssl_module_is_a_structured_failure(self):
        import builtins
        real_import = builtins.__import__

        def no_ssl(name, *args, **kwargs):
            if name == "ssl":
                raise ImportError("No module named 'ssl'")
            return real_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=no_ssl):
            checks = doctor.settings_checks(["--engine-bin", str(self.engine), "--model", str(self.model),
                                             "--port", str(free_port())])
        self.assertEqual([c for c in checks if c[0] == "tls"],
                         [("tls", False, "TLS needs Python's ssl module (No module named 'ssl')")])

    def test_doctor_json_in_a_fresh_process_without_ssl_is_a_failed_tls_check(self):
        if doctor.environment_problems():
            self.skipTest("the interpreter's packages do not match uv.lock: the doctor run would fail the python "
                          "check before the settings checks")
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp) / "ssl.py").write_text("raise ImportError(\"No module named 'ssl'\")\n")
            env = dict(os.environ, PYTHONPATH=temp + os.pathsep + os.environ.get("PYTHONPATH", ""))
            proc = subprocess.run([sys.executable, "-m", "serve.doctor", "--json", "--machine", "{}"],
                                  cwd=ROOT, env=env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, doctor.PROBLEMS, proc.stderr)
        self.assertNotIn("Traceback", proc.stderr)
        doc = json.loads(proc.stdout)
        self.assertEqual([c for c in doc["checks"] if c["id"] == "tls"],
                         [{"id": "tls", "status": "fail",
                           "message": "TLS needs Python's ssl module (No module named 'ssl')"}])


class ServesBasaltOverTls(unittest.TestCase):
    """doctor.serves_basalt reads a listener's /health: http first, then https without checking the certificate,
    so a self-signed Basalt reads as this server while it answers 200 or its starting 503."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.here = Path(self.dir.name)
        cert, key = generate_self_signed_cert()
        (self.here / "cert.pem").write_bytes(cert)
        (self.here / "key.pem").write_bytes(key)
        self.context = load_tls_context(self.here / "cert.pem", self.here / "key.pem").context

    def serve_tls(self, target) -> int:
        httpd = handler.serve(target, host="127.0.0.1", port=0, tls_context=self.context)
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close()))
        return httpd.server_address[1]

    def test_a_loaded_basalt_answers_over_https(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "Hi."), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.assertTrue(doctor.serves_basalt("127.0.0.1", self.serve_tls(svc)))

    def test_a_starting_basalt_is_basalt_too(self):
        router = Router([], shared=Shared(None), registry=Registry([("Alpha", "a.basalt")]))
        self.assertTrue(doctor.serves_basalt("127.0.0.1", self.serve_tls(router)))

    def test_another_service_is_not_basalt(self):
        from http.server import BaseHTTPRequestHandler

        class Other(BaseHTTPRequestHandler):
            def do_GET(self):
                body = b'{"service": "other"}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):
                pass

        httpd = handler.Server(("127.0.0.1", 0), Other, tls_context=self.context)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close()))
        self.assertFalse(doctor.serves_basalt("127.0.0.1", httpd.server_address[1]))

    def test_https_basalt_ignores_https_proxy(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "Hi."), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        port = self.serve_tls(svc)
        proxy = "http://127.0.0.1:1"
        with mock.patch.dict(os.environ, {"HTTPS_PROXY": proxy, "https_proxy": proxy,
                                          "HTTP_PROXY": proxy, "http_proxy": proxy,
                                          "NO_PROXY": "", "no_proxy": ""}):
            self.assertTrue(doctor.serves_basalt("127.0.0.1", port))

    def test_tls_alert_or_non_http_banner_does_not_crash(self):
        for banner in (b"\x15\x03\x03\x00\x02\x02\x0a", b"SSH-2.0-OpenSSH_9.0\r\n"):
            with self.subTest(banner=banner), socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                listener.listen(4)
                port = listener.getsockname()[1]
                stop = threading.Event()

                def reply(b=banner, ls=listener):
                    ls.settimeout(0.5)
                    while not stop.is_set():
                        try:
                            conn, _ = ls.accept()
                        except OSError:
                            continue
                        with conn:
                            try:
                                conn.sendall(b)
                            except OSError:
                                pass

                th = threading.Thread(target=reply, daemon=True)
                th.start()
                try:
                    self.assertFalse(doctor.serves_basalt("127.0.0.1", port))
                finally:
                    stop.set()
                    th.join(timeout=2)

    def test_silent_socket_times_out_once(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen(2)
            accepted = []

            def hold():
                conn, _ = listener.accept()
                accepted.append(conn)

            th = threading.Thread(target=hold, daemon=True)
            th.start()
            t0 = time.monotonic()
            try:
                self.assertFalse(doctor.serves_basalt("127.0.0.1", listener.getsockname()[1]))
                self.assertLess(time.monotonic() - t0, 3.5)
            finally:
                th.join(timeout=1)
                for c in accepted:
                    c.close()


if __name__ == "__main__":
    unittest.main()
