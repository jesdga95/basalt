#!/usr/bin/env python3
"""Unit tests for tools/basalt_mcp.py: the protocol, the tool answers and the start command (no engine, no server).

    python3 -m unittest tools/test_basalt_mcp.py
"""
import importlib.util
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("basalt_mcp", HERE / "basalt_mcp.py")
mcp = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mcp)

HEALTH = {"status": "ok", "model": "m", "loaded": True, "loading": False, "max_context": 1048576,
          "images": True, "api_key": False}
METRICS = {"live": {"state": "idle", "tok_s": 12.3, "queued": 0, "preempted": None,
                    "slots": {"total": 2, "active": 1}, "kv": {"used_tokens": 10, "capacity_tokens": 100}},
           "hardware": {"gpus": [{"index": 0, "mem_used": 1073741824, "mem_total": 2147483648,
                                  "util": 5, "temp": 40}]},
           "engine": {"version": "0.10.0", "commit": "abcdef123456"}}
MODELS = {"object": "list", "data": [{"id": "m", "status": {"value": "loaded"}, "asleep": False,
                                      "meta": {"n_ctx": 1048576}, "kv": {"default": "nvfp4"},
                                      "reasoning": {"supported_efforts": ["low", "none"]}}]}
CHAT = {"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
        "usage": {"completion_tokens": 4, "prompt_tokens": 5},
        "timings": {"predicted_per_second": 50.0, "prompt_per_second": 900.0, "time_to_first_token_ms": 12.0}}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(HEALTH)
        elif self.path == "/metrics":
            self._send(METRICS)
        elif self.path == "/v1/models":
            self._send(MODELS)
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(n)
        if self.path == "/v1/chat/completions":
            self._send(CHAT)
        else:
            self._send({"error": "not found"}, 404)


class McpTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = "http://127.0.0.1:%d" % cls.server.server_address[1]
        cls.tmp = tempfile.TemporaryDirectory()
        home = Path(cls.tmp.name) / "engine"
        (home / "bin").mkdir(parents=True)
        fake = home / "bin" / ("basalt.exe" if mcp.WIN else "basalt")
        fake.write_text("#!/bin/sh\necho fake doctor\n" if not mcp.WIN else "")
        if not mcp.WIN:
            fake.chmod(0o755)
        (home / "basalt_config.json").write_text(json.dumps({"server": {"port": 9123}}))
        key = Path(cls.tmp.name) / "key.txt"
        key.write_text("secret-key\n")
        cls.home, cls.config, cls.key_file = home, home / "basalt_config.json", key

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.tmp.cleanup()

    def cfg(self, **kw):
        base = dict(home=self.home, config=self.config, base_url=self.base, key=None, key_file=None, unit=None,
                    log_file=Path(self.tmp.name) / "server.log", state_dir=Path(self.tmp.name) / "state", timeout=5.0)
        base.update(kw)
        return mcp.Config(**base)

    # protocol
    def test_initialize_and_tools_list(self):
        cfg = self.cfg()
        init = mcp.handle_message(cfg, {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                                        "params": {"protocolVersion": mcp.PROTOCOL}})
        self.assertEqual(init["result"]["protocolVersion"], mcp.PROTOCOL)
        self.assertIn("tools", init["result"]["capabilities"])
        lst = mcp.handle_message(cfg, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        names = [t["name"] for t in lst["result"]["tools"]]
        self.assertEqual(names, ["basalt_status", "basalt_models", "basalt_health", "basalt_speed_test",
                                 "basalt_logs", "basalt_start", "basalt_stop", "basalt_doctor",
                                 "basalt_connect_info"])
        self.assertIsNone(mcp.handle_message(cfg, {"jsonrpc": "2.0", "method": "notifications/initialized"}))
        self.assertEqual(mcp.handle_message(cfg, {"jsonrpc": "2.0", "id": 3, "method": "nope"})["error"]["code"], -32601)

    def test_tools_call_and_unknown_tool(self):
        cfg = self.cfg()
        res = mcp.handle_message(cfg, {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                                       "params": {"name": "basalt_status"}})
        self.assertFalse(res["result"]["isError"])
        self.assertIn("GPU0: 1.0/2.0 GiB", res["result"]["content"][0]["text"])
        bad = mcp.handle_message(cfg, {"jsonrpc": "2.0", "id": 5, "method": "tools/call",
                                       "params": {"name": "nope", "arguments": {}}})
        self.assertTrue(bad["result"]["isError"])

    # tools
    def test_status(self):
        text, err = mcp.status_text(self.cfg())
        self.assertFalse(err)
        for want in ("model: m (loaded", "1/2 slots active", "decode: 12.3 tok/s", "KV: 10 of 100",
                     "engine: 0.10.0"):
            self.assertIn(want, text)

    def test_status_unreachable_is_information(self):
        text, err = mcp.status_text(self.cfg(base_url="http://127.0.0.1:1"))
        self.assertFalse(err)
        self.assertIn("not reachable", text)
        self.assertIn("basalt_start", text)

    def test_models(self):
        text, err = mcp.models_text(self.cfg())
        self.assertFalse(err)
        self.assertIn("m: loaded, context 1048576, kv default nvfp4, efforts low,none", text)

    def test_health_raw(self):
        text, err = mcp.health_text(self.cfg())
        self.assertFalse(err)
        self.assertIn('"status": "ok"', text)

    def test_speed_test(self):
        text, err = mcp.speed_test(self.cfg(), "hello", 8, None)
        self.assertFalse(err)
        self.assertIn("4 completion tokens", text)
        self.assertIn("engine: 50.0 tok/s decode", text)
        self.assertIn("answer: hi", text)

    def test_connect_info_never_prints_the_key(self):
        text, err = mcp.connect_text(self.cfg(key="secret-key", key_file=self.key_file))
        self.assertFalse(err)
        self.assertIn("OpenAI base URL:  %s/v1" % self.base, text)
        self.assertIn("Model:            m", text)
        self.assertNotIn("secret-key", text)

    def test_logs_from_file(self):
        log = Path(self.tmp.name) / "small.log"
        log.write_text("one\ntwo\nthree\n")
        text, err = mcp.logs_text(self.cfg(log_file=log), 2)
        self.assertFalse(err)
        self.assertEqual(text, "two\nthree")
        text, err = mcp.logs_text(self.cfg(log_file=Path(self.tmp.name) / "missing.log"), 5)
        self.assertTrue(err)

    @unittest.skipIf(mcp.WIN, "the placeholder binary is a shell script")
    def test_doctor_uses_the_engine_binary(self):
        text, err = mcp.doctor_text(self.cfg())
        self.assertFalse(err)
        self.assertIn("exit code 0", text)
        self.assertIn("fake doctor", text)

    # start command and settings
    def test_serve_command_is_a_fixed_list(self):
        cmd = mcp._serve_command(self.cfg(key_file=self.key_file))
        self.assertEqual(cmd[:4], [str(self.home / "bin" / ("basalt.exe" if mcp.WIN else "basalt")), "serve",
                                   "--config", str(self.config)])
        self.assertEqual(cmd[4:], ["--api-key-file", str(self.key_file)])

    def test_serve_command_needs_config_and_home(self):
        with self.assertRaises(mcp.ApiError):
            mcp._serve_command(self.cfg(config=Path(self.tmp.name) / "missing.json"))
        with self.assertRaises(mcp.ApiError):
            mcp._serve_command(self.cfg(home=Path(self.tmp.name) / "no-bin"))

    def test_build_config_port_from_the_config(self):
        old = os.environ.pop("BASALT_BASE_URL", None)
        try:
            cfg = mcp.build_config(["--home", str(self.home), "--config", str(self.config)])
        finally:
            if old is not None:
                os.environ["BASALT_BASE_URL"] = old
        self.assertEqual(cfg.base_url, "http://127.0.0.1:9123")

    def test_build_config_reads_key_file(self):
        cfg = mcp.build_config(["--home", str(self.home), "--config", str(self.config),
                                "--api-key-file", str(self.key_file)])
        self.assertEqual(cfg.key, "secret-key")
        self.assertEqual(cfg.key_file, self.key_file.resolve())

    def test_process_identity_of_this_process(self):
        self.assertIsNotNone(mcp.proc_identity(os.getpid()))
        self.assertFalse(mcp.proc_alive(os.getpid(), "wrong"))


if __name__ == "__main__":
    unittest.main()