"""HTTPS serving end to end: the live server over TLS, the --tls* command lines, and what a stalled or a
mid-request-gone client costs."""
from __future__ import annotations

import base64
import contextlib
import hashlib
import http.client
import io
import json
import os
import signal
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from serve.config import settings_view
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.tls import generate_self_signed_cert, load_tls_context, resolve_tls
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "serve" / "chat_template.jinja"
CHAT = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 32}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def service(key: str = "") -> Service:
    tok = ByteTokenizer()
    svc = Service(MockEngine(tok, "Hello.", max_context=4096), tok, ChatTemplate.from_file(TEMPLATE))
    svc.api_key = key
    return svc


def write_pair(directory: Path) -> tuple[Path, Path]:
    cert, key = generate_self_signed_cert()
    cert_path, key_path = directory / "cert.pem", directory / "key.pem"
    cert_path.write_bytes(cert)
    key_path.write_bytes(key)
    return cert_path, key_path


def strict_client(cert_path: Path) -> ssl.SSLContext:
    """A client that verifies the server's certificate and requires a clean TLS close_notify at EOF."""
    ctx = ssl.create_default_context(cafile=str(cert_path))
    ctx.suppress_ragged_eofs = False
    return ctx


def https_call(port: int, path: str, ctx: ssl.SSLContext, method: str = "GET", body=None, headers=None):
    """-> (status, headers, body bytes) over TLS the client verifies; an error answer's body comes along."""
    conn = http.client.HTTPSConnection("127.0.0.1", port, context=ctx, timeout=20)
    data = None
    hdrs = dict(headers or {})
    if body is not None:
        data = json.dumps(body).encode()
        hdrs.setdefault("Content-Type", "application/json")
    try:
        conn.request(method, path, data, hdrs)
        r = conn.getresponse()
        return r.status, r.headers, r.read()
    finally:
        conn.close()


def health(port: int, ctx: ssl.SSLContext | None = None) -> tuple[int, dict]:
    """GET /health over TLS (ctx) or plain HTTP until the server says it is up: it listens before its models are
    registered, so the first answers can be its starting 503."""
    for _ in range(100):
        if ctx is None:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            try:
                conn.request("GET", "/health")
                r = conn.getresponse()
                status, raw = r.status, r.read()
            finally:
                conn.close()
        else:
            status, _, raw = https_call(port, "/health", ctx)
        if status == 200:
            return status, json.loads(raw)
        time.sleep(0.1)
    return status, json.loads(raw)


class TlsServer(unittest.TestCase):
    """A live server on 127.0.0.1 with a TLS context loaded from a fresh self-signed pair."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.here = Path(self.dir.name)
        self.cert_path, self.key_path = write_pair(self.here)
        self.tls = load_tls_context(self.cert_path, self.key_path)
        self.client = strict_client(self.cert_path)
        self.httpd = self.start(service())

    def start(self, svc, port=0, **kw):
        httpd = serve(svc, host="127.0.0.1", port=port, tls_context=self.tls.context, **kw)
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close()))
        return httpd

    @property
    def port(self) -> int:
        return self.httpd.server_address[1]

    def get(self, path: str, **kw):
        return https_call(self.port, path, self.client, **kw)

    def test_health_models_and_the_page(self):
        status, _, raw = self.get("/health")
        self.assertEqual((status, json.loads(raw)["service"]), (200, "basalt"))
        status, _, raw = self.get("/v1/models")
        self.assertEqual((status, [m["id"] for m in json.loads(raw)["data"]]), (200, ["basalt"]))
        status, headers, raw = self.get("/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers.get("Content-Type", ""))
        self.assertTrue(headers.get("Content-Security-Policy", "").startswith("frame-ancestors"))
        self.assertIn(b"<html", raw.lower())

    def test_chat_completions_json_and_stream(self):
        status, _, raw = https_call(self.port, "/v1/chat/completions", self.client, "POST", CHAT)
        answer = json.loads(raw)
        self.assertEqual((status, answer["object"]), (200, "chat.completion"))
        self.assertEqual(answer["choices"][0]["message"]["content"], "Hello.")
        status, headers, raw = https_call(self.port, "/v1/chat/completions", self.client, "POST", {**CHAT, "stream": True})
        self.assertEqual(status, 200)
        self.assertIn("event-stream", headers.get("Content-Type", ""))
        events = [line[len("data: "):] for line in raw.decode().splitlines() if line.startswith("data: ")]
        self.assertEqual(events[-1], "[DONE]")
        chunks = [json.loads(e) for e in events[:-1]]
        self.assertTrue(chunks and all(c["object"] == "chat.completion.chunk" for c in chunks))
        self.assertEqual("".join(c["choices"][0]["delta"].get("content", "") for c in chunks), "Hello.")

    def test_anthropic_and_responses(self):
        status, _, raw = https_call(self.port, "/v1/messages", self.client, "POST",
                                    {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 32})
        msg = json.loads(raw)
        self.assertEqual((status, msg["type"], msg["id"][:4]), (200, "message", "msg_"))
        self.assertEqual("".join(c["text"] for c in msg["content"] if c["type"] == "text"), "Hello.")
        status, _, raw = https_call(self.port, "/v1/responses", self.client, "POST",
                                    {"input": "hi", "max_output_tokens": 32})
        resp = json.loads(raw)
        self.assertEqual((status, resp["status"]), (200, "completed"))
        text = "".join(c["text"] for o in resp["output"] if o["type"] == "message" for c in o["content"])
        self.assertEqual(text, "Hello.")

    def test_api_key_over_https(self):
        port = self.start(service("k3y"), port=free_port()).server_address[1]
        self.assertEqual(https_call(port, "/v1/models", self.client)[0], 401)
        for headers in ({"Authorization": "Bearer k3y"}, {"x-api-key": "k3y"}):
            self.assertEqual(https_call(port, "/v1/models", self.client, headers=headers)[0], 200, headers)
        status, _, raw = https_call(port, "/v1/chat/completions", self.client, "POST", CHAT,
                                    {"Authorization": "Bearer k3y"})
        self.assertEqual((status, json.loads(raw)["choices"][0]["message"]["content"]), (200, "Hello."))
        self.assertEqual(https_call(port, "/v1/chat/completions", self.client, "POST", CHAT,
                                    {"x-api-key": "wrong"})[0], 401)

    def test_split_web_port_over_https(self):
        api_port, web_port = free_port(), free_port()
        self.start(service(), port=api_port, web_host="127.0.0.1", web_port=web_port)
        self.assertEqual(https_call(api_port, "/health", self.client)[0], 200)
        self.assertEqual(https_call(web_port, "/health", self.client)[0], 200)
        status, _, raw = https_call(web_port, "/", self.client)
        self.assertEqual(status, 200)
        self.assertIn(b"window.BT_API_ORIGIN = location.protocol", raw)
        self.assertIn(f":{api_port}/".encode(), raw)
        self.assertEqual(https_call(api_port, "/", self.client)[0], 404)          # no page through the API port
        self.assertEqual(https_call(web_port, "/v1/models", self.client)[0], 404)  # no API through the page's
        origin = f"https://127.0.0.1:{web_port}"
        status, headers, _ = https_call(api_port, "/v1/models", self.client, headers={"Origin": origin})
        self.assertEqual((status, headers.get("Access-Control-Allow-Origin")), (200, origin))
        status, headers, _ = https_call(api_port, "/v1/models", self.client,
                                        headers={"Origin": f"http://127.0.0.1:{web_port}"})
        self.assertIsNone(headers.get("Access-Control-Allow-Origin"))
        status, headers, _ = https_call(api_port, "/v1/chat/completions", self.client, "OPTIONS",
                                        headers={"Origin": origin, "Access-Control-Request-Method": "POST"})
        self.assertEqual((status, headers.get("Access-Control-Allow-Origin")), (204, origin))

    def test_plain_http_to_the_tls_port(self):
        err = io.StringIO()
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        with contextlib.redirect_stderr(err):
            try:
                conn.request("GET", "/health")
                conn.getresponse().read()
                self.fail("plain HTTP was answered on the HTTPS port")
            except (OSError, http.client.HTTPException):
                pass
            finally:
                conn.close()
            self.assertNotIn("Traceback", err.getvalue())
            self.assertEqual(self.get("/health")[0], 200)                        # the server went on serving

    def test_a_stalled_handshake_does_not_block_the_server(self):
        with mock.patch("serve.tls.TLS_HANDSHAKE_S", 0.5):
            stalled = socket.create_connection(("127.0.0.1", self.port), timeout=10)
            try:
                time.sleep(0.05)                               # the worker thread enters finish_request under 0.5 s
                self.assertEqual(self.get("/health")[0], 200)  # the other worker threads serve on
                stalled.settimeout(10)
                t0 = time.monotonic()
                self.assertEqual(stalled.recv(16), b"")        # the deadline closed it
                self.assertLess(time.monotonic() - t0, 8)
                self.assertEqual(self.get("/health")[0], 200)
            finally:
                stalled.close()


class AutoModeLive(unittest.TestCase):
    """`--tls auto` resolved in the process: the cached pair serves HTTPS the cache's cert trusts."""

    def test_resolve_tls_serves_https_from_the_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            here = Path(tmp)
            a = types.SimpleNamespace(tls="auto", tls_cert="", tls_key="", host="127.0.0.1")
            cfg = resolve_tls(a, cache_dir=here / "cache")
            self.assertTrue(cfg.auto)
            self.assertEqual(cfg.cert_path, here / "cache" / "cert.pem")
            httpd = serve(service(), host="127.0.0.1", port=0, tls_context=cfg.context)
            self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close()))
            status, _, raw = https_call(httpd.server_address[1], "/health", strict_client(cfg.cert_path))
            self.assertEqual((status, json.loads(raw)["service"]), (200, "basalt"))


class SettingsView(unittest.TestCase):
    """What the console's /api/salty/config sees of a TLS start: the key's path and the flag's value stay out."""

    def test_the_key_file_and_flag_stay_out_of_the_view(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "basalt_config.json"
            cfg.write_text(json.dumps({"version": 2,
                                       "server": {"tls": "on", "tls-cert": "c.pem", "tls-key": "k.pem"},
                                       "models": [{"model": "m.basalt"}]}), encoding="utf-8")
            for cli in (["--tls", "on", "--tls-cert", "c.pem", "--tls-key", "s3cret"],
                        ["--tls", "on", "--tls-cert=c.pem", "--tls-key=s3cret"]):
                view = settings_view(str(cfg), cli)
                text = json.dumps(view)
                self.assertNotIn("s3cret", text)
                self.assertNotIn("k.pem", text)
                self.assertNotIn("tls-key", view["config"]["server"])
                self.assertEqual(view["config"]["server"]["tls-cert"], "c.pem")
                self.assertFalse(any("tls-key" in w for w in view["command_line"]))
                self.assertTrue(any("tls-cert" in w for w in view["command_line"]))


class StallEngine(MockEngine):
    """Holds its request until the client's cancel arrives, recording when that was."""

    def __init__(self, tokenizer):
        super().__init__(tokenizer, "ok", max_context=4096)
        self.started = threading.Event()
        self.cancelled_at = None

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stamps=None):
        self.started.set()
        if cancel.wait(5.0):
            self.cancelled_at = time.monotonic()
        return
        yield                                          # a generator, so the request can close it mid-flight


class MidRequestDisconnect(unittest.TestCase):
    """A client that leaves mid-request over ssl.SSLSocket: abrupt FIN and graceful TLS close_notify both cancel."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.cert_path, self.key_path = write_pair(Path(self.dir.name))
        self.client = strict_client(self.cert_path)
        tok = ByteTokenizer()
        self.engine = StallEngine(tok)
        svc = Service(self.engine, tok, ChatTemplate.from_file(TEMPLATE))
        httpd = serve(svc, host="127.0.0.1", port=0,
                      tls_context=load_tls_context(self.cert_path, self.key_path).context)
        self.port = httpd.server_address[1]
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close()))

    def _assert_disconnect_cancels(self, ctx: ssl.SSLContext, close_fn) -> None:
        self.engine.started.clear()
        self.engine.cancelled_at = None
        conn = http.client.HTTPSConnection("127.0.0.1", self.port, context=ctx, timeout=20)
        conn.request("POST", "/v1/chat/completions", json.dumps(CHAT).encode(), {"Content-Type": "application/json"})
        self.assertTrue(self.engine.started.wait(10))
        time.sleep(0.05)                               # the disconnect watcher is on this connection now
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            closed_at = time.monotonic()
            close_fn(conn.sock)
            deadline = closed_at + 5
            while self.engine.cancelled_at is None and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertIsNotNone(self.engine.cancelled_at, "the request was not cancelled")
            self.assertLess(self.engine.cancelled_at - closed_at, 2.0)
            status, _, raw = https_call(self.port, "/health", self.client)
            self.assertEqual((status, json.loads(raw)["service"]), (200, "basalt"))
        self.assertNotIn("Traceback", err.getvalue())

    def test_closing_the_client_cancels_the_request(self):
        self._assert_disconnect_cancels(self.client, lambda s: s.close())

    def test_graceful_tls_close_notify_cancels_the_request(self):
        def graceful_unwrap(sock):
            try:
                sock.unwrap()
            except (ssl.SSLError, OSError):
                pass
            sock.close()

        self._assert_disconnect_cancels(self.client, graceful_unwrap)
        tls12 = strict_client(self.cert_path)
        tls12.maximum_version = ssl.TLSVersion.TLSv1_2
        self._assert_disconnect_cancels(tls12, graceful_unwrap)


def start_process(*argv, env=None):
    """`python -m serve.server --mock-engine ...` as a subprocess, its output on one pipe."""
    e = dict(os.environ)
    e.update(env or {})
    return subprocess.Popen([sys.executable, "-m", "serve.server", "--mock-engine", *argv], cwd=str(ROOT),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                            errors="replace", env=e)


def read_until(p, marker, timeout=60):
    """Every output line up to the one holding `marker`; the process is killed when the timeout passes first."""
    killer = threading.Timer(timeout, p.kill)
    killer.daemon = True
    killer.start()
    lines = []
    try:
        for line in p.stdout:
            lines.append(line)
            if marker in line:
                return lines
        return lines                                   # the process ended before the marker
    finally:
        killer.cancel()


def ready_line(lines):
    """The ready line, or the failure with everything the process wrote."""
    for line in lines:
        if "[server] ready" in line:
            return line
    raise AssertionError("no ready line; the server wrote:\n" + "".join(lines))


def stop_server(p) -> tuple[int, str]:
    """End the server and hand back its exit status and remaining output. POSIX gets the server's Ctrl+C
    path; Windows has no signal a Python subprocess answers, so the process is terminated."""
    if os.name == "nt":
        p.terminate()
    else:
        p.send_signal(signal.SIGTERM)
    out = p.stdout.read()
    p.stdout.close()
    return p.wait(timeout=60), out


class ServerStarts(unittest.TestCase):
    """A started server process: it answered, and it ended without a crash (and cleanly where signals exist)."""

    def stopped(self, p):
        rc, out = stop_server(p)
        self.assertNotIn("Traceback", out)
        if os.name != "nt":
            self.assertEqual(rc, 0, out)
            self.assertIn("[server] stopped", out)
        return out


class AutoCertStart(ServerStarts):
    """`--tls auto` as a command line: the cache line, an HTTPS server the cached cert trusts, a clean stop."""

    def test_tls_auto_starts_answers_https_and_stops(self):
        home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        port = free_port()
        p = start_process("--port", str(port), "--tls", "auto",
                          env={"HOME": str(home), "USERPROFILE": str(home)})
        lines = read_until(p, "[server] ready")
        out = "".join(lines)
        ready = ready_line(lines)
        cert = home / ".cache" / "basalt" / "tls" / "cert.pem"
        self.assertTrue(cert.is_file(), out)
        self.assertTrue((cert.parent / "key.pem").is_file(), out)
        pem = "".join(l for l in cert.read_text(encoding="utf-8").splitlines()
                      if l.strip() and not l.startswith("-----"))
        fingerprint = hashlib.sha256(base64.b64decode(pem)).hexdigest()
        self.assertRegex(out, rf"\[server\] tls\s+auto cert=\S+ sha256={fingerprint}")
        self.assertRegex(ready, rf"https://127\.0\.0\.1:{port}/v1\s+openai\+anthropic\s+"
                                rf"stats https://127\.0\.0\.1:{port}/")
        status, body = health(port, strict_client(cert))
        self.assertEqual((status, body["service"]), (200, "basalt"))
        self.stopped(p)


class ConfigStart(ServerStarts):
    """A --config file's relative --tls-cert/--tls-key, and --tls off on the command line over the file."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.here = Path(self.dir.name)
        self.cert_path, self.key_path = write_pair(self.here)
        self.port = free_port()
        self.cfg = self.here / "basalt_config.json"
        self.cfg.write_text(json.dumps({"version": 2,
                                        "server": {"port": self.port, "tls": "on",
                                                   "tls-cert": "cert.pem", "tls-key": "key.pem"},
                                        "models": [{"model": "m.basalt"}]}), encoding="utf-8")

    def test_the_file_serves_https_and_the_command_line_turns_it_off(self):
        p = start_process("--config", str(self.cfg))
        lines = read_until(p, "[server] ready")
        out = "".join(lines)
        self.assertRegex(out, r"\[server\] tls\s+cert=\S+ sha256=[0-9a-f]{64}")    # the file's pair, not auto
        self.assertNotIn("auto cert=", out)
        self.assertRegex(ready_line(lines), rf"https://127\.0\.0\.1:{self.port}/v1")
        status, body = health(self.port, strict_client(self.cert_path))
        self.assertEqual((status, body["service"]), (200, "basalt"))
        self.stopped(p)

        other = free_port()
        p = start_process("--config", str(self.cfg), "--tls", "off", "--port", str(other))
        lines = read_until(p, "[server] ready")
        out = "".join(lines)
        self.assertRegex(ready_line(lines), rf"http://127\.0\.0\.1:{other}/v1")
        self.assertNotIn("sha256=", out)
        status, body = health(other)
        self.assertEqual((status, body["service"]), (200, "basalt"))
        self.stopped(p)

        home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        auto_port = free_port()
        p = start_process("--config", str(self.cfg), "--tls", "auto", "--port", str(auto_port),
                          env={"HOME": str(home), "USERPROFILE": str(home)})
        lines = read_until(p, "[server] ready")
        self.assertRegex("".join(lines), r"\[server\] tls\s+auto cert=\S+ sha256=[0-9a-f]{64}")
        auto_cert = home / ".cache" / "basalt" / "tls" / "cert.pem"
        status, body = health(auto_port, strict_client(auto_cert))
        self.assertEqual((status, body["service"]), (200, "basalt"))
        self.stopped(p)

    def test_command_line_pair_overrides_tls_off_in_config(self):
        from serve.config import build_parser, model_settings
        from serve.tls import tls_mode
        off_cfg = self.here / "off_config.json"
        off_cfg.write_text(json.dumps({"version": 2,
                                       "server": {"tls": "off", "tls-cert": "old.pem", "tls-key": "old.key"},
                                       "models": [{"model": "m.basalt"}]}), encoding="utf-8")
        ap = build_parser()
        a = model_settings(ap, ["--config", str(off_cfg), "--tls-cert", "c.pem", "--tls-key", "k.pem"])[0][0]
        self.assertEqual(tls_mode(a.tls, a.tls_cert, a.tls_key), "on")
        self.assertEqual((a.tls_cert, a.tls_key), ("c.pem", "k.pem"))
        a_half = model_settings(ap, ["--config", str(off_cfg), "--tls-cert", "c.pem"])[0][0]
        with self.assertRaisesRegex(ValueError, "--tls-cert needs --tls-key FILE"):
            tls_mode(a_half.tls, a_half.tls_cert, a_half.tls_key)


class RefusedStarts(unittest.TestCase):
    """The --tls* combinations and files a start refuses before it listens: exit 2 and one error line."""

    def refused(self, *argv) -> tuple[int, str]:
        r = subprocess.run([sys.executable, "-m", "serve.server", "--mock-engine", "--port", str(free_port()), *argv],
                           cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=60)
        return r.returncode, r.stderr

    def test_what_cannot_be_asked_for_together(self):
        for argv, why in ((("--tls", "on"), "--tls on needs --tls-cert FILE and --tls-key FILE"),
                          (("--tls-cert", "c.pem"), "--tls-cert needs --tls-key FILE"),
                          (("--tls-key", "k.pem"), "--tls-key needs --tls-cert FILE"),
                          (("--tls", "auto", "--tls-cert", "c.pem"), "not both")):
            with self.subTest(argv=argv):
                code, err = self.refused(*argv)
                self.assertEqual(code, 2, err)
                self.assertIn("[server] error:", err)
                self.assertIn(why, err)

    def test_a_named_certificate_that_is_not_there(self):
        gone = Path(self.enterContext(tempfile.TemporaryDirectory())) / "gone.pem"
        code, err = self.refused("--tls", "on", "--tls-cert", str(gone), "--tls-key", str(gone))
        self.assertEqual(code, 2, err)
        self.assertIn("[server] error: --tls-cert: file not found:", err)


class BusyPortAuto(unittest.TestCase):
    """A failed start writes no cache: --tls auto resolves only after its listeners are up."""

    def test_a_busy_port_stops_an_auto_start_before_it_writes_a_cert(self):
        home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with socket.socket() as taken:
            taken.bind(("127.0.0.1", 0))
            taken.listen()
            port = taken.getsockname()[1]
            r = subprocess.run([sys.executable, "-m", "serve.server", "--mock-engine", "--port", str(port),
                                "--tls", "auto"], cwd=str(ROOT), capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=60,
                               env={**os.environ, "HOME": str(home), "USERPROFILE": str(home)})
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn(f"port {port} is in use (--port N)", r.stderr)
        self.assertFalse((home / ".cache" / "basalt" / "tls" / "cert.pem").exists())


if __name__ == "__main__":
    unittest.main()