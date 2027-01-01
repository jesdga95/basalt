"""MongrelKV HTTP API, security policy, prefix-cache isolation, and conformance tests."""
from __future__ import annotations

import base64
import http.client
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from serve.api.mongrelkv import (  # noqa: E402
    CACHE_SALT_KEY,
    MongrelKvConfig,
    REQUEST_KEY as MONGREL_KV_KEY,
    checked as checked_mongrel_kv,
    compute_cache_salt,
    engine_key as mongrel_kv_engine_key,
    escape_standard_cache_salt,
)
from serve.config import build_parser  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.process import ProcessEngine  # noqa: E402
from serve.engine.process_lines import request_err  # noqa: E402
from serve.engine.process_prefix import prefix_key  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.router import Router  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.startup import Registry  # noqa: E402
from serve.tests.support import free_port  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402


def _find_mongrelkv_root() -> Path | None:
    for cand in (
        Path(os.environ["MONGRELKV_DIR"]) if os.environ.get("MONGRELKV_DIR") else None,
        ROOT / "build" / "_deps" / "mongrelkv-src",
        ROOT.parent / "mongrelkv",
        ROOT.parent / "MongrelKV",
    ):
        if cand is not None and cand.is_dir():
            return cand
    return None


def _find_conformance_dir() -> Path | None:
    env = os.environ.get("MONGRELKV_CONFORMANCE_DIR")
    if env and Path(env).is_dir():
        return Path(env)
    mk_root = _find_mongrelkv_root()
    if mk_root is not None and (mk_root / "conformance").is_dir():
        return mk_root / "conformance"
    return None


def _has_mongrelkv_pkg() -> bool:
    try:
        import mongrelkv  # noqa: F401
        return True
    except ImportError:
        mk_root = _find_mongrelkv_root()
        if mk_root is not None and (mk_root / "python").is_dir():
            py_dir = str(mk_root / "python")
            if py_dir not in sys.path:
                sys.path.insert(0, py_dir)
            try:
                import mongrelkv  # noqa: F401
                return True
            except ImportError:
                return False
        return False


class TestMongrelKvUnit(unittest.TestCase):
    def test_zero_overhead_fast_path(self):
        self.assertEqual(checked_mongrel_kv({}, None), (None, ""))
        self.assertEqual(checked_mongrel_kv({"messages": []}, MongrelKvConfig()), (None, ""))
        self.assertEqual(mongrel_kv_engine_key(None, ""), "")

    def test_cache_salt_escaping_and_normative_v1_formula(self):
        self.assertEqual(escape_standard_cache_salt("tenant-a"), "tenant-a")
        self.assertEqual(escape_standard_cache_salt("mongrelkv:deadbeef"), "standard:mongrelkv:deadbeef")
        meta, salt = checked_mongrel_kv({"cache_salt": "mongrelkv:forged"}, None)
        self.assertIsNone(meta)
        self.assertEqual(salt, "standard:mongrelkv:forged")

        s1 = compute_cache_salt(["a" * 64], tenant_id="t1", pos_offset=0,
                                system_prompt_sha256="b" * 64, base_fingerprint="c" * 64)
        s2 = compute_cache_salt(["a" * 64], tenant_id="t2", pos_offset=0,
                                system_prompt_sha256="b" * 64, base_fingerprint="c" * 64)
        s3 = compute_cache_salt(["a" * 64], tenant_id="t1", pos_offset=16,
                                system_prompt_sha256="b" * 64, base_fingerprint="c" * 64)
        self.assertTrue(s1.startswith("mongrelkv:") and len(s1) == 74)
        self.assertNotEqual(s1, s2)
        self.assertNotEqual(s1, s3)

    def test_cli_flags_and_engine_forwarding(self):
        parser = build_parser()
        a = parser.parse_args([
            "--enable-mongrel-kv-dir", "/tmp/d1",
            "--enable-mongrel-kv-dir", "/tmp/d2",
            "--mongrel-kv-hmac-key-file", "/tmp/key.txt",
            "--mongrel-kv-base-fingerprint", "/tmp/bfp.json",
            "--mongrel-kv-allow-inline",
        ])
        cfg = MongrelKvConfig.from_args(a)
        self.assertEqual(cfg.allowed_dirs, ("/tmp/d1", "/tmp/d2"))
        self.assertEqual(cfg.hmac_key_file, "/tmp/key.txt")
        self.assertEqual(cfg.base_fingerprint_path, "/tmp/bfp.json")
        self.assertTrue(cfg.allow_inline)
        self.assertEqual(
            cfg.engine_flags(),
            [
                "--enable-mongrel-kv-dir", "/tmp/d1",
                "--enable-mongrel-kv-dir", "/tmp/d2",
                "--mongrel-kv-hmac-key-file", "/tmp/key.txt",
                "--mongrel-kv-base-fingerprint", "/tmp/bfp.json",
                "--mongrel-kv-allow-inline",
            ],
        )

    def test_request_err_maps_mongrelkv_to_400_value_error(self):
        err = request_err("mongrelkv: invalid page magic")
        self.assertIs(type(err), ValueError)

    def test_sampling_keys_and_prefix_key_isolation(self):
        meta = {
            "page_path": "sub/my page.mkkv",
            "pos_offset": 12,
            "sha256": "a" * 64,
            "crc32": "01020304",
            "cache_salt": "mongrelkv:" + "b" * 64,
            "tenant": "tenant one",
            "folded": False,
        }
        keys = ProcessEngine.sampling_keys({MONGREL_KV_KEY: meta, CACHE_SALT_KEY: meta["cache_salt"]})
        self.assertIn("mk_page=sub/my%20page.mkkv", keys)
        self.assertIn("mk_pos=12", keys)
        self.assertIn("mk_sha256=" + "a" * 64, keys)
        self.assertIn("mk_crc32=01020304", keys)
        self.assertIn("mk_tenant=tenant%20one", keys)
        self.assertIn("mk_folded=0", keys)

        k1 = prefix_key({MONGREL_KV_KEY: meta, CACHE_SALT_KEY: meta["cache_salt"]}, None, "s", False)
        k2 = prefix_key({}, None, "s", False)
        k3 = prefix_key({CACHE_SALT_KEY: "standard:mongrelkv:abc"}, None, "s", False)
        self.assertNotEqual(k1, k2)
        self.assertNotEqual(k1, k3)
        self.assertNotEqual(k2, k3)


@unittest.skipUnless(_has_mongrelkv_pkg() and _find_conformance_dir() is not None,
                     "canonical mongrelkv package and conformance fixtures required")
class TestMongrelKvConformanceAndSecurity(unittest.TestCase):
    def setUp(self):
        self.conf = _find_conformance_dir()
        assert self.conf is not None
        self.tmp = Path(tempfile.mkdtemp(prefix="basalt_mk_py_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_positive_mkkv_mhsp_and_chsp_fail_closed(self):
        vectors = json.loads((self.conf / "vectors.json").read_text(encoding="utf-8"))
        cfg = MongrelKvConfig(allowed_dirs=(str(self.conf),))
        for vec in vectors["positive"]:
            req = {"mongrel_kv": {"page_path": vec["path"], "sha256": vec["sha256"], "crc32": vec["crc32_hex"]}}
            if vec["format"] == "CHSP":
                with self.assertRaisesRegex(ValueError, "CHSP|unsupported"):
                    checked_mongrel_kv(req, cfg)
            else:
                meta, salt = checked_mongrel_kv(req, cfg)
                self.assertIsNotNone(meta)
                self.assertEqual(meta["sha256"], vec["sha256"])
                self.assertEqual(meta["crc32"], vec["crc32_hex"])
                self.assertTrue(salt.startswith("mongrelkv:"))

    def test_mhsp_nonzero_pos_offset_fails_closed(self):
        cfg = MongrelKvConfig(allowed_dirs=(str(self.conf),))
        with self.assertRaisesRegex(ValueError, "pos_offset == 0"):
            checked_mongrel_kv({"mongrel_kv": {"page_path": "positive/mhsp_v1.mhsp", "pos_offset": 4}}, cfg)

    def test_all_negative_fixtures_fail_closed(self):
        vectors = json.loads((self.conf / "vectors.json").read_text(encoding="utf-8"))
        cfg = MongrelKvConfig(allowed_dirs=(str(self.conf),))
        for vec in vectors["negative"]:
            with self.assertRaises(ValueError, msg=f"negative vector {vec['id']} must fail closed"):
                checked_mongrel_kv({"mongrel_kv": {"page_path": vec["path"]}}, cfg)
        for vec in vectors["negative_security"]:
            if vec["id"] == "corrupt_crc32":
                with self.assertRaises(ValueError):
                    checked_mongrel_kv(
                        {"mongrel_kv": {"page_path": vec["page_path"], "crc32": vec["expected_crc32_hex"]}}, cfg
                    )

    def test_bound_security_bundle_and_provenance(self):
        vectors = json.loads((self.conf / "vectors.json").read_text(encoding="utf-8"))
        bb = vectors["security"]["bound_bundle"]
        hmac_file = self.tmp / "hmac_key.txt"
        hmac_file.write_text(bb["hmac_key_utf8"] + "\n", encoding="utf-8")
        os.chmod(hmac_file, 0o644)
        bad_perm_cfg = MongrelKvConfig(allowed_dirs=(str(self.conf),), hmac_key_file=str(hmac_file))
        with self.assertRaisesRegex(ValueError, "0600|owner-only"):
            checked_mongrel_kv(
                {"mongrel_kv": {"page_path": bb["page_path"], "manifest_path": bb["manifest_path"]}},
                bad_perm_cfg,
                messages=[{"role": "system", "content": "You are a concise, faithful assistant answering from memory."}],
            )
        os.chmod(hmac_file, 0o600)
        cfg = MongrelKvConfig(
            allowed_dirs=(str(self.conf),),
            hmac_key_file=str(hmac_file),
            base_fingerprint_path=str(self.conf / bb["base_fingerprint_path"]),
        )
        # Bound bundle verified with matching effective system prompt + HMAC + .raw + combined checksum + vo_basis + is_oscar_rv_folded
        bound_sys_prompt = "You are a concise, faithful assistant answering from memory."
        meta, salt = checked_mongrel_kv(
            {"mongrel_kv": {
                "page_path": bb["page_path"],
                "manifest_path": bb["manifest_path"],
                "system_prompt_sha256": bb["expected_system_prompt_sha256"],
                "runtime_oscar_rv_folded": bb["expected_is_oscar_rv_folded"],
                "crc32": bb["expected_crc32_hex"],
                "sha256": bb["expected_page_sha256"],
            }},
            cfg,
            messages=[{"role": "system", "content": bound_sys_prompt}, {"role": "user", "content": "hi"}],
        )
        self.assertIsNotNone(meta)
        self.assertTrue(salt.startswith("mongrelkv:"))
        self.assertEqual(meta.get("sys_sha256"), bb["expected_system_prompt_sha256"])

        # /v1/completions (messages=None) MUST fail closed on prompt-bound pages (spec/SECURITY.md §2.1)
        with self.assertRaises(ValueError):
            checked_mongrel_kv(
                {"mongrel_kv": {"page_path": bb["page_path"], "manifest_path": bb["manifest_path"]}},
                cfg,
                messages=None,
            )
        with self.assertRaises(ValueError):
            checked_mongrel_kv(
                {"mongrel_kv": {
                    "page_path": bb["page_path"],
                    "manifest_path": bb["manifest_path"],
                    "system_prompt_sha256": bb["expected_system_prompt_sha256"],
                }},
                cfg,
                messages=None,
            )

        # Wrong system prompt fails closed
        with self.assertRaises(ValueError):
            checked_mongrel_kv(
                {"mongrel_kv": {"page_path": bb["page_path"], "manifest_path": bb["manifest_path"]}},
                cfg,
                messages=[{"role": "system", "content": "Tampered system prompt"}],
            )

        # Wrong runtime_oscar_rv_folded fails closed
        with self.assertRaises(ValueError):
            checked_mongrel_kv(
                {"mongrel_kv": {
                    "page_path": bb["page_path"],
                    "manifest_path": bb["manifest_path"],
                    "system_prompt_sha256": bb["expected_system_prompt_sha256"],
                    "runtime_oscar_rv_folded": not bb["expected_is_oscar_rv_folded"],
                }},
                cfg,
                messages=[{"role": "system", "content": bound_sys_prompt}],
            )

        # Thinking/reasoning controls fail closed across OpenAI/Anthropic/Responses/llama.cpp
        for bad_req in (
            {"mongrel_kv": {"page_path": bb["page_path"]}, "enable_thinking": True},
            {"mongrel_kv": {"page_path": bb["page_path"]}, "reasoning_effort": "high"},
            {"mongrel_kv": {"page_path": bb["page_path"]}, "reasoning": {"effort": "high"}},
            {"mongrel_kv": {"page_path": bb["page_path"]}, "reasoning": {}},
            {"mongrel_kv": {"page_path": bb["page_path"]}, "reasoning": {"summary": "auto"}},
            {"mongrel_kv": {"page_path": bb["page_path"]}, "output_config": {"effort": "high"}},
            {"mongrel_kv": {"page_path": bb["page_path"]}, "max_thinking_tokens": 16},
            {"mongrel_kv": {"page_path": bb["page_path"]}, "effort": "high"},
            {"mongrel_kv": {"page_path": bb["page_path"]}, "reasoning_budget": 16},
            {"mongrel_kv": {"page_path": bb["page_path"]}, "reasoning_budget_tokens": 16},
            {"mongrel_kv": {"page_path": bb["page_path"]}, "thinking": {"type": "enabled"}},
            {"mongrel_kv": {"page_path": bb["page_path"]}, "thinking": {}},
            {"mongrel_kv": {"page_path": bb["page_path"]}, "thinking": {"budget_tokens": 1024}},
            {"mongrel_kv": {"page_path": bb["page_path"]}, "thinking": {"type": "disabled", "budget_tokens": 1024}},
            {"mongrel_kv": {"page_path": bb["page_path"]}, "chat_template_kwargs": {"effort_name": "high"}},
            {"mongrel_kv": {"page_path": bb["page_path"]}, "chat_template_kwargs": {"reasoning": {"effort": "high"}}},
            {"mongrel_kv": {"page_path": bb["page_path"]}, "mongrel_kv_page_handle": "h1"},
            {"mongrel_kv": {"page_path": bb["page_path"], "unknown_extra_field": 1}},
        ):
            with self.assertRaises(ValueError, msg=f"thinking control must fail closed: {bad_req}"):
                checked_mongrel_kv(bad_req, cfg, messages=[{"role": "system", "content": bound_sys_prompt}])

        # Pre-stream multimodal + MongrelKV fails closed (incl. audio_url, document, untyped media dicts)
        for bad_part in (
            {"type": "input_image", "image_url": "data:image/png;base64,AA=="},
            {"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64,AA=="}},
            {"type": "document", "source": {"type": "base64", "data": "AA=="}},
            {"image_url": {"url": "data:image/png;base64,AA=="}},
        ):
            with self.assertRaisesRegex(ValueError, "multimodal"):
                checked_mongrel_kv(
                    {"mongrel_kv": {"page_path": "positive/mkkv_v2_mixed_l23q8_restq4.mkkv"}},
                    MongrelKvConfig(allowed_dirs=(str(self.conf),)),
                    messages=[{"role": "user", "content": [bad_part]}],
                )

        # Unbound chat page cache_salt matches C++ engine / spec §5 (empty system_prompt_sha256)
        unbound_cfg = MongrelKvConfig(allowed_dirs=(str(self.conf),))
        ub_meta, ub_salt = checked_mongrel_kv(
            {"mongrel_kv": {"page_path": "positive/mkkv_v2_mixed_l23q8_restq4.mkkv"}},
            unbound_cfg,
            messages=[{"role": "user", "content": "hi"}],
        )
        self.assertIsNotNone(ub_meta)
        self.assertEqual(
            ub_salt,
            compute_cache_salt([ub_meta["sha256"]], tenant_id="", pos_offset=0, system_prompt_sha256="", base_fingerprint=""),
        )

    def test_adversarial_filesystem_symlinks_traversal_and_fifo(self):
        allowed = self.tmp / "allowed"
        outside = self.tmp / "outside"
        allowed.mkdir()
        outside.mkdir()
        good = allowed / "good.mkkv"
        secret = outside / "secret.mkkv"
        shutil.copyfile(self.conf / "positive" / "mkkv_v2_mixed_l23q8_restq4.mkkv", good)
        shutil.copyfile(self.conf / "positive" / "mkkv_v2_mixed_l23q8_restq4.mkkv", secret)
        (allowed / "leaf_sym.mkkv").symlink_to(secret)
        (allowed / "dir_sym").symlink_to(outside)
        fifo = allowed / "trap.mkkv"
        os.mkfifo(fifo)

        cfg = MongrelKvConfig(allowed_dirs=(str(allowed),))
        for bad_path in ("../outside/secret.mkkv", str(secret), "leaf_sym.mkkv", "dir_sym/secret.mkkv",
                         "trap.mkkv", "good.mkkv\x00bad"):
            with self.assertRaises(ValueError, msg=f"path {bad_path!r} must fail closed"):
                checked_mongrel_kv({"mongrel_kv": {"page_path": bad_path}}, cfg)

    def test_inline_disabled_by_default_and_opt_in(self):
        raw = (self.conf / "positive" / "mkkv_v2_mixed_l23q8_restq4.mkkv").read_bytes()
        b64 = base64.b64encode(raw).decode("ascii")
        with self.assertRaises(ValueError):
            checked_mongrel_kv({"mongrel_kv": {"page_b64": b64}}, MongrelKvConfig())
        meta, salt = checked_mongrel_kv(
            {"mongrel_kv": {"page_b64": b64}},
            MongrelKvConfig(allow_inline=True),
        )
        self.assertIsNotNone(meta)
        self.assertTrue(salt.startswith("mongrelkv:"))


@unittest.skipUnless(_has_mongrelkv_pkg() and _find_conformance_dir() is not None,
                     "canonical mongrelkv package and conformance fixtures required")
class TestMongrelKvHttpServer(unittest.TestCase):
    def setUp(self):
        self.conf = _find_conformance_dir()
        assert self.conf is not None
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, ["ok"], max_context=4096)
        tpl = (ROOT / "serve/chat_template.jinja").read_text(encoding="utf-8")
        self.svc = Service(self.engine, self.tok, ChatTemplate(tpl), model_name="test-model")
        self.svc.mongrel_kv = MongrelKvConfig(allowed_dirs=(str(self.conf),))
        self.router = Router([self.svc])
        self.httpd = serve(self.router, port=0)
        self.port = self.httpd.server_address[1]
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def _post(self, path: str, body: dict) -> tuple[int, dict]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request("POST", path, body=json.dumps(body), headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            data = json.loads(resp.read().decode("utf-8"))
            return resp.status, data
        finally:
            conn.close()

    def test_http_400_on_invalid_and_200_on_valid_across_endpoints(self):
        # 1. OpenAI chat completions: invalid page -> HTTP 400
        status, _ = self._post("/v1/chat/completions", {
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "mongrel_kv": {"page_path": "../escape.mkkv"},
        })
        self.assertEqual(status, 400)

        # 2. OpenAI chat completions: valid MKKV -> HTTP 200 and validated sampling keys passed to engine
        self.engine.requests.clear()
        status, body = self._post("/v1/chat/completions", {
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "mongrel_kv": {"page_path": "positive/mkkv_v2_mixed_l23q8_restq4.mkkv"},
        })
        self.assertEqual(status, 200, body)
        self.assertTrue(self.engine.requests)
        sampling = self.engine.requests[-1][1]
        self.assertIn(MONGREL_KV_KEY, sampling)
        self.assertTrue(sampling[CACHE_SALT_KEY].startswith("mongrelkv:"))

        # 3. Smuggled internal _mongrel_kv / _cache_salt fields MUST be overwritten/cleared
        self.engine.requests.clear()
        status, _ = self._post("/v1/chat/completions", {
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "_mongrel_kv": {"page_path": "/etc/passwd"},
            "_cache_salt": "mongrelkv:forged",
        })
        self.assertEqual(status, 200)
        sampling = self.engine.requests[-1][1]
        self.assertIsNone(sampling.get(MONGREL_KV_KEY))
        self.assertEqual(sampling.get(CACHE_SALT_KEY), "")

        # 4. /v1/responses: CHSP -> HTTP 400; reasoning.effort=high -> HTTP 400; multimodal -> HTTP 400
        status, _ = self._post("/v1/responses", {
            "model": "test-model",
            "input": "hello",
            "mongrel_kv": {"page_path": "positive/chsp_v1.chsp"},
        })
        self.assertEqual(status, 400)
        status, _ = self._post("/v1/responses", {
            "model": "test-model",
            "input": "hello",
            "reasoning": {"effort": "high"},
            "mongrel_kv": {"page_path": "positive/mkkv_v2_mixed_l23q8_restq4.mkkv"},
        })
        self.assertEqual(status, 400)
        status, _ = self._post("/v1/responses", {
            "model": "test-model",
            "input": [{"type": "message", "role": "user",
                       "content": [{"type": "input_image", "image_url": "data:image/png;base64,AA=="}]}],
            "mongrel_kv": {"page_path": "positive/mkkv_v2_mixed_l23q8_restq4.mkkv"},
        })
        self.assertEqual(status, 400)

        # 5. /v1/messages: invalid page -> HTTP 400; multimodal -> HTTP 400
        status, _ = self._post("/v1/messages", {
            "model": "test-model",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}],
            "mongrel_kv": {"page_path": "negative/bad_magic.bin"},
        })
        self.assertEqual(status, 400)
        status, _ = self._post("/v1/chat/completions", {
            "model": "test-model",
            "stream": True,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
            ]}],
            "mongrel_kv": {"page_path": "positive/mkkv_v2_mixed_l23q8_restq4.mkkv"},
        })
        self.assertEqual(status, 400)

        # 6. /v1/completions: bound_page.mkkv with non-empty system_prompt_sha256 MUST fail closed HTTP 400
        status, _ = self._post("/v1/completions", {
            "model": "test-model",
            "prompt": "hello",
            "mongrel_kv": {"page_path": "security/bound_page.mkkv"},
        })
        self.assertEqual(status, 400)

        # 7. /v1/completions/stream & KoboldAI: smuggling _mongrel_kv/_cache_salt or top-level mongrel_kv MUST fail closed
        for bad_line in (
            json.dumps({"model": "test-model", "stream": False,
                        "mongrel_kv": {"page_path": "positive/mkkv_v2_mixed_l23q8_restq4.mkkv"}}) + "\n"
            + json.dumps({"prompt": "hi"}) + "\n",
            json.dumps({"model": "test-model", "stream": False}) + "\n"
            + json.dumps({"prompt": "hi", "sampling": {"_cache_salt": "mongrelkv:forged"}}) + "\n",
            json.dumps({"model": "test-model", "stream": False}) + "\n"
            + json.dumps({"prompt": "hi", "sampling": {"_mongrel_kv": {"page_path": "secret.mkkv"}}}) + "\n",
        ):
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
            try:
                conn.request("POST", "/v1/completions/stream", body=bad_line.encode("utf-8"),
                             headers={"Content-Type": "application/x-ndjson"})
                resp = conn.getresponse()
                resp.read()
                self.assertEqual(resp.status, 400, f"expected 400 for {bad_line!r}")
            finally:
                conn.close()

        for kpath in ("/api/v1/generate", "/api/extra/generate/stream"):
            status, _ = self._post(kpath, {
                "prompt": "hello",
                "mongrel_kv": {"page_path": "positive/mkkv_v2_mixed_l23q8_restq4.mkkv"},
            })
            self.assertEqual(status, 400)
            self.engine.requests.clear()
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
            try:
                conn.request("POST", kpath, body=json.dumps({"prompt": "hello", "cache_salt": "mongrelkv:forged"}),
                             headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                resp.read()
                self.assertEqual(resp.status, 200)
            finally:
                conn.close()
            self.assertEqual(self.engine.requests[-1][1].get(CACHE_SALT_KEY), "standard:mongrelkv:forged")

        # 8. /v1/completions: disabled when allowlist cleared -> HTTP 400
        self.svc.mongrel_kv = MongrelKvConfig()
        status, _ = self._post("/v1/completions", {
            "model": "test-model",
            "prompt": "hello",
            "mongrel_kv": {"page_path": "positive/mkkv_v2_mixed_l23q8_restq4.mkkv"},
        })
        self.assertEqual(status, 400)

    def test_props_capabilities_and_resident_page_cache_isolation(self):
        def _get(path: str) -> tuple[int, dict]:
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
            try:
                conn.request("GET", path)
                resp = conn.getresponse()
                return resp.status, json.loads(resp.read().decode("utf-8"))
            finally:
                conn.close()

        def _req(method: str, path: str, body: dict | None = None, headers: dict | None = None) -> tuple[int, dict]:
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
            try:
                hdrs = {"Content-Type": "application/json", **(headers or {})}
                conn.request(method, path, body=json.dumps(body) if body is not None else None, headers=hdrs)
                resp = conn.getresponse()
                return resp.status, json.loads(resp.read().decode("utf-8"))
            finally:
                conn.close()

        # 1. /props reports truthful dynamic capabilities by loaded dialect + enabled flag
        orig_dialect = self.svc.dialect
        try:
            _caps = {"supports_reasoning_effort": False}
            self.svc.dialect = type("D", (), {"name": "gemma4", "caps": _caps})()
            st, props = _get("/props")
            self.assertEqual(st, 200)
            self.assertTrue(props["supports_mongrel_kv"])
            self.assertFalse(props["supports_mongrel_kv_hybrid"])
            self.assertEqual(props["mongrel_kv_format"], "mkkv")

            self.svc.dialect = type("D", (), {"name": "qwen4", "caps": _caps})()
            st, props = _get("/props")
            self.assertEqual(st, 200)
            self.assertTrue(props["supports_mongrel_kv"])
            self.assertTrue(props["supports_mongrel_kv_hybrid"])
            self.assertEqual(props["mongrel_kv_format"], "mhsp")

            self.svc.dialect = type("D", (), {"name": "deepseek41", "caps": _caps})()
            st, props = _get("/props")
            self.assertEqual(st, 200)
            self.assertFalse(props["supports_mongrel_kv"])
            self.assertEqual(props["mongrel_kv_format"], "")
        finally:
            self.svc.dialect = orig_dialect

        # 2. /v1/mongrelkv/pages disabled unless allow_inline=True -> HTTP 400
        raw_mkkv = (self.conf / "positive" / "mkkv_v2_mixed_l23q8_restq4.mkkv").read_bytes()
        b64_mkkv = base64.b64encode(raw_mkkv).decode("ascii")
        st, _ = _req("POST", "/v1/mongrelkv/pages", {"page_b64": b64_mkkv})
        self.assertEqual(st, 400)

        # 3. Enable inline + register page for tenant-a, verify tenant-b isolation, inject, then delete
        self.svc.mongrel_kv = MongrelKvConfig(allowed_dirs=(str(self.conf),), allow_inline=True)
        st, reg = _req("POST", "/v1/mongrelkv/pages", {"page_b64": b64_mkkv}, {"X-Tenant-Id": "tenant-a"})
        self.assertEqual(st, 200, reg)
        handle = reg["handle"]
        self.assertEqual(reg["format"], "mkkv")

        # CHSP rejected fail-closed on /v1/mongrelkv/pages
        raw_chsp = (self.conf / "positive" / "chsp_v1.chsp").read_bytes()
        st, _ = _req("POST", "/v1/mongrelkv/pages", {"page_b64": base64.b64encode(raw_chsp).decode("ascii")},
                     {"X-Tenant-Id": "tenant-a"})
        self.assertEqual(st, 400)

        # Cross-tenant lookup fails closed (HTTP 400)
        st, _ = _req("POST", "/v1/chat/completions", {
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "mongrel_kv_page_handle": handle,
        }, {"X-Tenant-Id": "tenant-b"})
        self.assertEqual(st, 400)

        # Owning tenant succeeds (HTTP 200)
        st, _ = _req("POST", "/v1/chat/completions", {
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "mongrel_kv_page_handle": handle,
        }, {"X-Tenant-Id": "tenant-a"})
        self.assertEqual(st, 200)

        # Cross-tenant DELETE fails 404, owning tenant DELETE succeeds 200, subsequent use fails 400
        st, _ = _req("DELETE", f"/v1/mongrelkv/pages/{handle}", headers={"X-Tenant-Id": "tenant-b"})
        self.assertEqual(st, 404)
        st, _ = _req("DELETE", f"/v1/mongrelkv/pages/{handle}", headers={"X-Tenant-Id": "tenant-a"})
        self.assertEqual(st, 200)
        st, _ = _req("POST", "/v1/chat/completions", {
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "mongrel_kv_page_handle": handle,
        }, {"X-Tenant-Id": "tenant-a"})
        self.assertEqual(st, 400)

        # 4. Bug 9: auto-generated page handle never overwrites an explicit handle on UUID collision
        from unittest import mock as _mock
        explicit_hid = "mkp_" + ("a" * 24)
        st, reg_exp = _req("POST", "/v1/mongrelkv/pages",
                           {"page_b64": b64_mkkv, "handle": explicit_hid}, {"X-Tenant-Id": "tenant-col"})
        self.assertEqual(st, 200, reg_exp)
        self.assertEqual(reg_exp["handle"], explicit_hid)
        fake_u1 = type("U", (), {"hex": "a" * 32})()
        fake_u2 = type("U", (), {"hex": "b" * 32})()
        with _mock.patch("serve.api.mongrelkv.uuid.uuid4", side_effect=[fake_u1, fake_u2]):
            st, reg_auto = _req("POST", "/v1/mongrelkv/pages", {"page_b64": b64_mkkv}, {"X-Tenant-Id": "tenant-col"})
        self.assertEqual(st, 200, reg_auto)
        self.assertEqual(reg_auto["handle"], "mkp_" + ("b" * 24))
        self.assertIsNotNone(self.svc.mongrel_kv_pages.get("tenant-col", explicit_hid))

        # 5. Cross-check: omitted tenant ("") and literal "default" tenant are isolated; duplicate conflicting
        # X-Tenant-Id headers fail closed with HTTP 400 across POST/DELETE/inference routes
        st, reg_anon = _req("POST", "/v1/mongrelkv/pages", {"page_b64": b64_mkkv, "handle": "anon-h"})
        self.assertEqual(st, 200, reg_anon)
        st, _ = _req("POST", "/v1/chat/completions", {
            "model": "test-model", "messages": [{"role": "user", "content": "hi"}],
            "mongrel_kv_page_handle": "anon-h",
        }, {"X-Tenant-Id": "default"})
        self.assertEqual(st, 400)
        st, _ = _req("DELETE", "/v1/mongrelkv/pages/anon-h", headers={"X-Tenant-Id": "default"})
        self.assertEqual(st, 404)
        self.assertNotEqual(compute_cache_salt(["a" * 64], tenant_id=""),
                            compute_cache_salt(["a" * 64], tenant_id="default"))

        def _raw_dup_tenant(method: str, path: str, body: dict | None = None) -> int:
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
            try:
                conn.putrequest(method, path)
                payload = json.dumps(body).encode("utf-8") if body is not None else b""
                if body is not None:
                    conn.putheader("Content-Type", "application/json")
                    conn.putheader("Content-Length", str(len(payload)))
                conn.putheader("X-Tenant-Id", "tenant-a")
                conn.putheader("X-Tenant-Id", "tenant-b")
                conn.endheaders(payload if body is not None else None)
                resp = conn.getresponse()
                resp.read()
                return resp.status
            finally:
                conn.close()

        self.assertEqual(_raw_dup_tenant("POST", "/v1/mongrelkv/pages", {"page_b64": b64_mkkv}), 400)
        self.assertEqual(_raw_dup_tenant("DELETE", "/v1/mongrelkv/pages/anon-h"), 400)
        self.assertEqual(_raw_dup_tenant("POST", "/v1/chat/completions", {
            "model": "test-model", "messages": [{"role": "user", "content": "hi"}],
            "mongrel_kv_page_handle": "anon-h",
        }), 400)
        self.assertEqual(_raw_dup_tenant("POST", "/v1/completions", {
            "model": "test-model", "prompt": "hi", "mongrel_kv_page_handle": "anon-h",
        }), 400)
        self.assertEqual(_raw_dup_tenant("POST", "/v1/responses", {
            "model": "test-model", "input": "hi", "mongrel_kv_page_handle": "anon-h",
        }), 400)
        self.assertEqual(_raw_dup_tenant("POST", "/v1/messages", {
            "model": "test-model", "max_tokens": 8,
            "messages": [{"role": "user", "content": "hi"}], "mongrel_kv_page_handle": "anon-h",
        }), 400)

        # 6. Bug 5e: /v1/completions/stream and KoboldAI reject top-level mongrel_kv_page_handle / mongrelkv_page_handle
        for hkey in ("mongrel_kv_page_handle", "mongrelkv_page_handle"):
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
            try:
                ndjson = json.dumps({"model": "test-model", hkey: "anon-h"}) + "\n"
                conn.request("POST", "/v1/completions/stream", body=ndjson,
                             headers={"Content-Type": "application/x-ndjson"})
                resp = conn.getresponse()
                resp.read()
                self.assertEqual(resp.status, 400, f"/v1/completions/stream must reject {hkey}")
            finally:
                conn.close()
            for kpath in ("/api/v1/generate", "/api/extra/generate/stream"):
                st, _ = _req("POST", kpath, {"prompt": "hello", hkey: "anon-h"})
                self.assertEqual(st, 400, f"{kpath} must reject {hkey}")

        # 7. Bug 5f: bodyless DELETE with allowed Origin (no Content-Type) succeeds 200; disallowed Origin -> 403;
        # URL-encoded handle unquotes cleanly; OPTIONS CORS includes DELETE; ?model= routes DELETE
        st, _ = _req("POST", "/v1/mongrelkv/pages", {"page_b64": b64_mkkv, "handle": "enc.handle_1"})
        self.assertEqual(st, 200)
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            # Disallowed cross-origin DELETE -> 403
            conn.request("DELETE", "/v1/mongrelkv/pages/enc%2Ehandle_1",
                         headers={"Origin": "https://evil.example"})
            resp = conn.getresponse()
            resp.read()
            self.assertEqual(resp.status, 403)
            # Unknown ?model= -> 404
            conn.request("DELETE", "/v1/mongrelkv/pages/enc%2Ehandle_1?model=no-such-model")
            resp = conn.getresponse()
            resp.read()
            self.assertEqual(resp.status, 404)
            # Same-origin bodyless DELETE with Origin header and NO Content-Type + URL-encoded handle -> 200
            conn.request("DELETE", "/v1/mongrelkv/pages/enc%2Ehandle_1?model=test-model",
                         headers={"Origin": f"http://127.0.0.1:{self.port}"})
            resp = conn.getresponse()
            body = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(resp.status, 200, body)
            self.assertEqual(body["handle"], "enc.handle_1")
            # CORS preflight advertises DELETE
            conn.request("OPTIONS", "/v1/mongrelkv/pages/x",
                         headers={"Origin": f"http://127.0.0.1:{self.port}"})
            resp = conn.getresponse()
            resp.read()
            if resp.getheader("Access-Control-Allow-Methods"):
                self.assertIn("DELETE", resp.getheader("Access-Control-Allow-Methods"))
        finally:
            conn.close()

    def test_batch_process_disables_alone_solo_handoff_and_byield_for_mongrelkv(self):
        """Bug 4c: MongrelKV requests in batch mode must use BGEN directly (never alone GEN/SGEN or BYIELD)."""
        import queue
        import threading
        from serve.engine.process_run import EngineRun
        from serve.engine.slots import AdmissionQueue
        pe = ProcessEngine.__new__(ProcessEngine)
        pe._run = EngineRun(ended=False)
        pe.info = {"batch_slots": 2, "slot_cache": 1, "slot0_solo": 1, "solo_any_slot": 1, "continuous": 0}
        pe.max_context = 4096
        pe.silence_s = 0.0
        pe.batch = 2
        pe.last = {}
        pe._tl = threading.local()
        pe.slot_busy = [False, False]
        pe.slot_held = [0, 0]
        pe.slot_epoch = [0, 0]
        pe.slot_used = [0.0, 0.0]
        pe.slot_order = [0, 1]
        pe.slot_session = [None, None]
        pe.slot_ends = 0
        pe._run.slot_q = [queue.Queue(), queue.Queue()]
        pe.waiting = 0
        pe.wait_lens = []
        pe.admitting = 0
        pe.prefix_waiting = 0
        pe.prompt_waiting = 0
        pe.gen = 1
        pe.ctl_epoch = 0
        pe.starting = False
        pe.slot_cv = threading.Condition()
        pe.ctl = threading.Lock()
        pe.admission = AdmissionQueue()
        pe._ctl_mode = "none"
        pe._ctl_result = None
        pe._ctl_erred = False
        pe._yielded = None
        pe.PASS_MIN = 1
        sent: list[str] = []
        pe.alive = lambda: True
        pe._send = lambda line, target=None: sent.append(line)
        pe._start_read = lambda *a, **kw: None
        pe._reset_read = lambda: None
        pe._reset_windows = lambda: None
        pe._release_control = lambda: pe.ctl.release()
        pe._take_prefix_control = lambda *a, **kw: (pe.ctl.acquire(), (yield from ()))[0]
        pe.sampling_keys = lambda s: (
            " mk_page=a.mkkv cache_salt=mongrelkv:" + ("a" * 64) if s.get(MONGREL_KV_KEY) else ""
        )
        pe._meet = lambda handle, gen, adapter="": ([0, 0], set())
        pe._held_of = lambda held: 0
        pe._behind_read = lambda n: False
        pe._shorter_waiting = lambda unread, room, k=1: 128
        pe._unread = lambda r: r
        pe.pick_slot = lambda meets, sz, session, pin, turns, hint=None: 0
        pe.note_slot_choice = lambda *a, **kw: None
        pe.claim_slot = lambda *a, **kw: None
        pe.free_slot = lambda s, g: pe.slot_busy.__setitem__(s, False)
        pe.slot_hint = lambda stamps: None
        pe.stamp_slot = lambda stamps, s: None
        pe._hold = lambda s, n, cancelled=False: None
        pe._note_bdone = lambda s, f: None
        pe._bdone_last = lambda f: None
        pe._check_bdone = lambda *a, **kw: None
        pe.eos_ids = lambda: set()
        pe._may_go_solo = lambda *a, **kw: True
        pe._note_run = lambda *a, **kw: None
        pe._record_runs = lambda *a, **kw: None
        pe._carry_run = lambda *a, **kw: None
        pe._drain_control = lambda *a, **kw: None
        pe.progress = None
        pe._ends_soon = lambda r: False
        pe._note_first_reused = lambda *a, **kw: None
        pe._prefix_ready = lambda h: None
        pe._count_window = lambda n: None
        pe._wlock = lambda: pe._run.wlock
        pe._set_resume_effective = lambda *a, **kw: None
        pe.prompt_progress = lambda: {}
        pe._read_queue_clear = lambda: None
        pe._bstop_and_drain = lambda *a, **kw: None

        def _run_batch(samp: dict) -> list[str]:
            sent.clear()
            pe.slot_busy = [False, False]
            pe._yielded = None
            pe._ctl_result = None
            pe._run.slot_q = [queue.Queue(), queue.Queue()]
            cancel = threading.Event()
            held = {"handle": 7, "gen": 1}

            def _fake_control(c, token, idle=None, **kw):
                if idle is not None:
                    idle()  # triggers BGEN BYIELD iff can_yield() is True
                yield None  # heartbeat -> triggers SGEN BYIELD iff can_yield() is True
                if pe._ctl_mode == "batch":
                    pe._ctl_result = (0, 1)
                    pe._run.slot_q[0].put("BT 0 42")
                    pe._run.slot_q[0].put("BDONE 0 1 stop 1.0 0 0 0 0 0 0 0")
                else:
                    pe._ctl_result = None
                if pe._ctl_mode == "solo":
                    c.set()

            pe._control = _fake_control
            gen = pe._generate_batched([1, 2, 3, 4], held, 4, 8, samp, cancel, None, None, None)
            list(gen)
            return list(sent)

        plain_cmds = _run_batch({})
        self.assertTrue(any(c.startswith("SGEN ") for c in plain_cmds), f"harness expected SGEN for plain req, got {plain_cmds}")
        self.assertTrue(any(c.startswith("BYIELD ") for c in plain_cmds), f"harness expected BYIELD for plain req, got {plain_cmds}")

        mk_cmds = _run_batch({MONGREL_KV_KEY: {"page_path": "a.mkkv"}})
        self.assertTrue(any(c.startswith("BGEN ") for c in mk_cmds), f"expected BGEN for MongrelKV req, got {mk_cmds}")
        self.assertFalse(any(c.startswith(("GEN ", "SGEN ", "BYIELD ", "BSTOP ")) for c in mk_cmds),
                         f"MongrelKV must never emit GEN/SGEN/BYIELD/BSTOP(going_solo) in batch mode, got {mk_cmds}")

    def test_fast_mkkv_path_avoids_fp32_decode_and_preserves_all_security_checks(self):
        """Verify MKKV validation never invokes eager FP32 dequantize while catching all negative/security errors."""
        from unittest import mock as _mock
        from mongrelkv import mkkv as mk_mkkv  # type: ignore[import-not-found]
        from serve.api.mongrelkv import MongrelKvPageStore

        vectors = json.loads((self.conf / "vectors.json").read_text(encoding="utf-8"))
        cfg = MongrelKvConfig(allowed_dirs=(str(self.conf),), allow_inline=True)
        store = MongrelKvPageStore()

        def _forbid(*args, **kwargs):
            raise AssertionError("eager Python FP32 MKKV decode must not be invoked on validation/forwarding path")

        with _mock.patch.object(mk_mkkv, "parse_mkkv", side_effect=_forbid), \
             _mock.patch.object(mk_mkkv, "dequantize_mkkv_tensor", side_effect=_forbid):
            # 1. All positive MKKV v1/v2 fixtures validate via disk, inline, register(), and page_handle without FP32 decode
            for vec in vectors["positive"]:
                if vec["format"] != "MKKV":
                    continue
                meta, salt = checked_mongrel_kv(
                    {"mongrel_kv": {"page_path": vec["path"], "sha256": vec["sha256"], "crc32": vec["crc32_hex"]}},
                    cfg,
                )
                self.assertIsNotNone(meta)
                self.assertEqual(meta["sha256"], vec["sha256"])
                self.assertEqual(meta["crc32"], vec["crc32_hex"])
                self.assertTrue(salt.startswith("mongrelkv:"))

                raw = (self.conf / vec["path"]).read_bytes()
                b64 = base64.b64encode(raw).decode("ascii")
                meta_in, salt_in = checked_mongrel_kv({"mongrel_kv": {"page_b64": b64}}, cfg)
                self.assertEqual(meta_in["sha256"], vec["sha256"])
                self.assertEqual(salt_in, salt)

                entry = store.register(raw, tenant_id="fast-t", config=cfg)
                meta_h, salt_h = checked_mongrel_kv(
                    {"mongrel_kv": {"page_handle": entry.handle, "tenant_id": "fast-t",
                                    "sha256": vec["sha256"], "crc32": vec["crc32_hex"]}},
                    cfg,
                    page_store=store,
                )
                self.assertEqual(meta_h["sha256"], vec["sha256"])
                self.assertEqual(meta_h["crc32"], vec["crc32_hex"])
                self.assertEqual(meta_h["inline_b64"], b64)
                self.assertTrue(salt_h.startswith("mongrelkv:"))

                # Handle negative integrity checks must still fail closed
                with self.assertRaises(ValueError):
                    checked_mongrel_kv(
                        {"mongrel_kv": {"page_handle": entry.handle, "tenant_id": "fast-t", "crc32": "deadbeef"}},
                        cfg, page_store=store,
                    )
                with self.assertRaises(ValueError):
                    checked_mongrel_kv(
                        {"mongrel_kv": {"page_handle": entry.handle, "tenant_id": "fast-t", "sha256": "0" * 64}},
                        cfg, page_store=store,
                    )
                # Local SWA MKKV handle with pos_offset > 0 must fail closed
                if vec["scope"] == "fa_plus_22":
                    with self.assertRaisesRegex(ValueError, "local SWA"):
                        checked_mongrel_kv(
                            {"mongrel_kv": {"page_handle": entry.handle, "tenant_id": "fast-t", "pos_offset": 8}},
                            cfg, page_store=store,
                        )
                self.assertTrue(store.delete("fast-t", entry.handle))
                self.assertIsNone(store.get_b64("fast-t", entry.handle))

            # 2. All negative MKKV conformance fixtures MUST fail closed on the fast path
            for vec in vectors["negative"]:
                if vec["format"] != "MKKV":
                    continue
                with self.assertRaises(ValueError, msg=f"fast MKKV path must reject {vec['id']}"):
                    checked_mongrel_kv({"mongrel_kv": {"page_path": vec["path"]}}, cfg)
                raw = (self.conf / vec["path"]).read_bytes()
                with self.assertRaises(ValueError, msg=f"fast MKKV inline must reject {vec['id']}"):
                    checked_mongrel_kv({"mongrel_kv": {"page_b64": base64.b64encode(raw).decode("ascii")}}, cfg)
                with self.assertRaises(ValueError, msg=f"fast MKKV register must reject {vec['id']}"):
                    store.register(raw, tenant_id="fast-t", config=cfg)

            # 3. Synthetic trailing byte & corrupted CRC32 fail closed on the fast path
            valid_bf16 = (self.conf / "positive" / "mkkv_v1_bf16.mkkv").read_bytes()
            with self.assertRaises(ValueError):
                store.register(valid_bf16 + b"\x00", tenant_id="fast-t", config=cfg)
            with self.assertRaises(ValueError):
                checked_mongrel_kv(
                    {"mongrel_kv": {"page_b64": base64.b64encode(valid_bf16).decode("ascii"), "crc32": "00000000"}},
                    cfg,
                )

            # 4. scope_id = 8 ("generic_global") for Gemma 4 30L, 60L, E2B + negative cases
            import struct

            def _mk_scope8(ver: int, nkv: int, ntok: int, lids: list[int], hd: int, v1_glob: int = 1) -> bytes:
                out = bytearray()
                out.extend(struct.pack("<4sHBBHHIHH", b"MKKV", ver, 8, 0 if ver == 1 else 0xFF, 0, nkv, ntok, len(lids), 0))
                dlen = ntok * nkv * hd * 2
                payload = b"\x80\x3f" * (dlen // 2)
                for lid in lids:
                    if ver == 1:
                        out.extend(struct.pack("<HHBBIIII", lid, hd, v1_glob, 0, dlen, dlen, 0, 0))
                    else:
                        out.extend(struct.pack("<HHBBBBIIII", lid, hd, 1, 0, 0, 0, dlen, dlen, 0, 0))
                    out.extend(payload)
                    out.extend(payload)
                return bytes(out)

            for ver, nkv, lids in (
                (2, 2, [5, 11, 17, 23, 29]),
                (1, 4, [5, 11, 17, 23, 29, 35, 41, 47, 53, 59]),
                (2, 1, [4, 9, 14]),
            ):
                wire = _mk_scope8(ver, nkv, 2, lids, 512)
                meta_s8, salt_s8 = checked_mongrel_kv(
                    {"mongrel_kv": {"page_b64": base64.b64encode(wire).decode("ascii"), "pos_offset": 8}},
                    cfg,
                )
                self.assertEqual(meta_s8["pos_offset"], 8)
                self.assertEqual(len(meta_s8["sha256"]), 64)
                self.assertTrue(salt_s8.startswith("mongrelkv:"))
            # Non-ascending, v1 is_global=0, n_layers=0, n_layers=65 must fail closed
            for bad in (
                _mk_scope8(2, 2, 1, [11, 5], 64),
                _mk_scope8(1, 2, 1, [5, 11], 64, v1_glob=0),
                _mk_scope8(2, 2, 1, [], 64),
                _mk_scope8(2, 2, 1, list(range(65)), 64),
            ):
                with self.assertRaises(ValueError):
                    checked_mongrel_kv(
                        {"mongrel_kv": {"page_b64": base64.b64encode(bad).decode("ascii")}},
                        cfg,
                    )


if __name__ == "__main__":
    unittest.main()
