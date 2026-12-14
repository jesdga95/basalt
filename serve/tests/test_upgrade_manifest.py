"""The release manifest: the minisign signature over release.json and the SHA-256 of the archive an upgrade installs."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from serve import upgrade
from serve.tests.test_upgrade import NEW, OLD, PLATFORM, _FakeGitHub, make_archive, make_engine, wait_for

# ---- Ed25519 signing, only here: the upgrade verifies, and its verifier is held to minisign's own file format ----


def keypair(seed: bytes = b"\x07" * 32):
    """The secret scalar, its nonce prefix, the public key line and its base64, all from one seed."""
    digest = hashlib.sha512(seed).digest()
    scalar = (int.from_bytes(digest[:32], "little") & ((1 << 254) - 8)) | (1 << 254)
    public = upgrade._ed_encode(upgrade._ed_mul(upgrade._BASE, scalar))
    line = b"Ed" + b"\x12\x34\x56\x78\x9a\xbc\xde\xf0" + public
    return scalar, digest[32:], line, base64.b64encode(line).decode()


def sign(message: bytes, scalar: int, prefix: bytes, public: bytes) -> bytes:
    """One raw Ed25519 signature: minisign's legacy file signature and its global signature are both this."""
    r = int.from_bytes(hashlib.sha512(prefix + message).digest(), "little") % upgrade._L
    R = upgrade._ed_encode(upgrade._ed_mul(upgrade._BASE, r))
    k = int.from_bytes(hashlib.sha512(R + public + message).digest(), "little") % upgrade._L
    return R + ((r + k * scalar) % upgrade._L).to_bytes(32, "little")


def minisig(data: bytes, alg: str = "Ed", trusted: str = "basalt v9.9.9", seed: bytes = b"\x07" * 32) -> bytes:
    """A signature file in minisign 0.11's shape: the record line, the trusted comment and its global signature."""
    scalar, prefix, line, _ = keypair(seed)
    public = line[10:]
    body = data if alg == "Ed" else hashlib.blake2b(data, digest_size=64).digest()
    record = alg.encode() + line[2:10] + sign(body, scalar, prefix, public)
    global_sig = sign(record[10:] + trusted.encode(), scalar, prefix, public)
    return ("untrusted comment: signature from minisign secret key\n"
            + base64.b64encode(record).decode() + "\n"
            + f"trusted comment: {trusted}\n"
            + base64.b64encode(global_sig).decode() + "\n").encode()


class SignatureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.key = keypair()[3]
        self.data = b'{"schema": 1, "tag": "v9.9.9"}'

    def test_a_minisign_signature_verifies(self):
        self.assertTrue(upgrade.minisign_verify(self.data, minisig(self.data), self.key))

    def test_the_prehashed_algorithm_verifies(self):
        self.assertTrue(upgrade.minisign_verify(self.data, minisig(self.data, alg="ED"), self.key))

    def test_a_changed_manifest_is_refused(self):
        self.assertFalse(upgrade.minisign_verify(self.data + b" ", minisig(self.data), self.key))

    def test_a_changed_trusted_comment_is_refused(self):
        lines = minisig(self.data).decode().splitlines()
        lines[2] = "trusted comment: basalt v9.9.8"
        self.assertFalse(upgrade.minisign_verify(self.data, ("\n".join(lines) + "\n").encode(), self.key))

    def test_another_key_is_refused(self):
        self.assertFalse(upgrade.minisign_verify(self.data, minisig(self.data), keypair(b"\x08" * 32)[3]))

    def test_the_pinned_key_is_the_documented_one(self):
        self.assertEqual(upgrade.RELEASE_KEY,
                         "RWRhA2IaIZdjqpYwsI09d0kn79OedZqql6BE0BIpxuM49IRvLdET+a65")


def publish(api, name: str, data: bytes, *, doc=None, tag: str = NEW) -> dict:
    """One release with the archive, release.json and its signature, sized as GitHub reports them."""
    entry = {"name": name, "platform": PLATFORM, "size": len(data),
             "sha256": hashlib.sha256(data).hexdigest(), "cuda_version": "13.0.2"}
    manifest = doc if doc is not None else {"schema": 1, "version": tag.lstrip("v"), "tag": tag,
                                            "commit": "0" * 40, "min_driver": 0, "assets": [entry]}
    text = json.dumps(manifest).encode()
    signature = minisig(text)
    api.files[name] = data
    api.files[upgrade.MANIFEST_NAME] = text
    api.files[upgrade.MANIFEST_SIG_NAME] = signature
    api.release = {"tag_name": tag, "html_url": "https://example.invalid/notes",
                   "published_at": "2026-12-13T00:00:00Z",
                   "assets": [{"name": name, "size": len(data), "browser_download_url": api.url(name)},
                              {"name": upgrade.MANIFEST_NAME, "size": len(text),
                               "browser_download_url": api.url(upgrade.MANIFEST_NAME)},
                              {"name": upgrade.MANIFEST_SIG_NAME, "size": len(signature),
                               "browser_download_url": api.url(upgrade.MANIFEST_SIG_NAME)}]}
    return manifest


class ManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = _FakeGitHub()
        cls.thread = threading.Thread(target=cls.api.serve_forever, daemon=True)
        cls.thread.start()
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
        self.pinned = mock.patch.object(upgrade, "RELEASE_KEY", keypair()[3])
        self.pinned.start()
        self.addCleanup(self.pinned.stop)
        self.tree = Path(self.tmp.name) / self._testMethodName
        make_engine(self.tree / "bin" / "basalt", OLD)
        (self.tree / "serve").mkdir(parents=True)
        (self.tree / "serve" / "server.py").write_text("# the server\n", encoding="utf-8")
        archive = Path(self.tmp.name) / f"basalt-{NEW}-{PLATFORM}.tar.gz"
        self.data = make_archive(archive, NEW, NEW)
        self.manager = upgrade.Manager(self.tree, engine_bin=self.tree / "bin" / "basalt")

    def test_the_check_records_the_sha256_of_the_manifest(self):
        publish(self.api, f"basalt-{NEW}-{PLATFORM}.tar.gz", self.data)
        snap = self.manager.check_now()
        self.assertTrue(snap["available"], snap)
        self.assertIsNone(snap["reason"], snap)
        self.assertEqual(self.manager.info["asset"]["sha256"], hashlib.sha256(self.data).hexdigest())
        self.manager.start()
        snap = wait_for(self.manager, ("restarting", "failed"))
        self.assertEqual(snap["state"], "restarting", snap)

    def test_an_archive_that_does_not_match_is_refused(self):
        publish(self.api, f"basalt-{NEW}-{PLATFORM}.tar.gz", self.data)
        self.manager.check_now()
        swapped = bytearray(self.data)
        swapped[0] ^= 1
        self.api.files[f"basalt-{NEW}-{PLATFORM}.tar.gz"] = bytes(swapped)
        self.manager.start()
        snap = wait_for(self.manager, ("restarting", "failed"))
        self.assertEqual(snap["state"], "failed", snap)
        self.assertIn("SHA-256", snap["error"])
        self.assertIn(OLD, (self.tree / "bin" / "basalt").read_text(encoding="utf-8"))

    def test_a_manifest_without_the_pinned_signature_is_not_offered(self):
        publish(self.api, f"basalt-{NEW}-{PLATFORM}.tar.gz", self.data)
        text = self.api.files[upgrade.MANIFEST_NAME]
        self.api.files[upgrade.MANIFEST_SIG_NAME] = minisig(text, seed=b"\x09" * 32)
        snap = self.manager.check_now()
        self.assertIn("signature", snap["reason"] or "")
        with self.assertRaises(upgrade.UpgradeError) as caught:
            self.manager.start()
        self.assertEqual(caught.exception.status, 409)

    def test_a_manifest_that_names_another_release_is_refused(self):
        publish(self.api, f"basalt-{NEW}-{PLATFORM}.tar.gz", self.data,
                doc={"schema": 1, "version": "9.9.8", "tag": "v9.9.8", "commit": "0" * 40,
                     "min_driver": 0, "assets": []})
        snap = self.manager.check_now()
        self.assertIn("names", snap["reason"] or "")

    def test_a_release_without_a_manifest_still_installs(self):
        name = f"basalt-{NEW}-{PLATFORM}.tar.gz"
        self.api.files[name] = self.data
        self.api.release = {"tag_name": NEW, "html_url": "https://example.invalid/notes",
                            "published_at": "2026-12-13T00:00:00Z",
                            "assets": [{"name": name, "size": len(self.data),
                                        "browser_download_url": self.api.url(name)}]}
        snap = self.manager.check_now()
        self.assertIsNone(snap["reason"], snap)
        self.assertNotIn("sha256", self.manager.info["asset"])
        self.manager.start()
        snap = wait_for(self.manager, ("restarting", "failed"))
        self.assertEqual(snap["state"], "restarting", snap)
