"""Tests for mtp_fetch.py against a fake checkpoint behind a mocked urlopen: range checks, sha256 verification and refetch,
inventory revisions, --repo and --revision, the draft layer's geometry.

    python -m unittest discover -s tools/convert -p test_mtp_fetch.py"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import struct
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "convert"))
import mtp_fetch as M  # noqa: E402


def shard(tensors):
    """A safetensors file: [u64 header length][JSON header][data]. A tensor is (name, bytes) or (name, bytes, shape)."""
    header, data = {}, b""
    for name, blob, *shape in tensors:
        header[name] = {"dtype": "BF16", "shape": shape[0] if shape else [len(blob) // 2],
                        "data_offsets": [len(data), len(data) + len(blob)]}
        data += blob
    h = json.dumps(header).encode()
    return struct.pack("<Q", len(h)) + h + data


A, B, X = bytes(range(64)), bytes(range(100, 164)) * 2, b"\x07" * 48
FILES = {"model-1.safetensors": shard([("model.x", X), ("mtp.a", A)]), "model-2.safetensors": shard([("mtp.b", B)])}
INDEX = json.dumps({"weight_map": {"model.x": "model-1.safetensors", "mtp.a": "model-1.safetensors",
                                   "mtp.b": "model-2.safetensors"}}).encode()
HASHES = {"mtp.a": hashlib.sha256(A).hexdigest(), "mtp.b": hashlib.sha256(B).hexdigest()}


class Response(io.BytesIO):
    def __init__(self, body, status, headers):
        super().__init__(body)
        self.status, self.headers = status, headers

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class Mirror:
    """urlopen for the fake checkpoint. `ignore_range`: answer 200 with the whole file (`cut`: cut to length);
    `wrong`: flip these tensors' bytes."""

    def __init__(self, ignore_range=False, cut=False, wrong=()):
        self.ignore_range, self.cut, self.wrong, self.ranges = ignore_range, cut, set(wrong), []

    def __call__(self, req, timeout=None):
        name = req.full_url.rsplit("/", 1)[1]
        body = INDEX if name == "model.safetensors.index.json" else FILES[name]
        rng = req.get_header("Range")
        if rng is None:
            return Response(body, 200, {"Content-Length": str(len(body))})
        a, b = map(int, rng.split("=")[1].split("-"))
        self.ranges.append((name, a, b))
        if self.ignore_range:
            return Response(body[:b - a + 1] if self.cut else body, 200, {})
        part = body[a:b + 1]
        if any(t in self.wrong and self.span(name, t) == (a, b) for t in ("mtp.a", "mtp.b")):
            part = bytes(x ^ 0xFF for x in part)
        return Response(part, 206, {"Content-Range": "bytes %d-%d/%d" % (a, b, len(body))})

    @staticmethod
    def span(name, tensor):
        raw = FILES[name]
        n = struct.unpack("<Q", raw[:8])[0]
        meta = json.loads(raw[8:8 + n]).get(tensor)
        return (8 + n + meta["data_offsets"][0], 8 + n + meta["data_offsets"][1] - 1) if meta else None


class FetchCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        self.patches = [mock.patch.object(M, "SHA256", HASHES), mock.patch.object(M.time, "sleep", lambda s: None),
                        mock.patch.object(M, "REPO", M.PINNED), mock.patch.object(M, "REVISION", M.PINNED_REVISION),
                        mock.patch.object(M, "ASKED", False)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def fetch(self, mirror):
        with mock.patch.object(M.urllib.request, "urlopen", mirror), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            M.fetch(str(self.out), None)
        return err.getvalue()

    def tensor(self, name):
        return (self.out / "tensors" / (name + ".bin")).read_bytes()

    def run_main(self, urlopen, *argv):
        with mock.patch.object(M.urllib.request, "urlopen", urlopen), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            M.main(list(argv) + ["--out", str(self.out)])


class Ranges(FetchCase):
    def test_check_range(self):
        M.check_range(206, "bytes 10-19/100", 10, 19)
        for status, cr in ((200, None), (200, "bytes 10-19/100"), (206, "bytes 0-9/100"), (206, None)):
            with self.subTest(status=status, cr=cr), self.assertRaises(IOError):
                M.check_range(status, cr, 10, 19)

    def test_a_mirror_that_ignores_range_is_refused(self):
        for cut in (False, True):                 # the whole file, or cut to the asked length (such a proxy)
            with self.subTest(cut=cut), mock.patch.object(M.urllib.request, "urlopen", Mirror(True, cut)), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaisesRegex(IOError, "not honoured"):
                M.get(M.REPO + "model-1.safetensors", 8, 15)

    def test_fetch_from_an_honest_mirror(self):
        self.fetch(Mirror())
        self.assertEqual((self.tensor("mtp.a"), self.tensor("mtp.b")), (A, B))
        manifest = json.loads((self.out / "mtp-manifest.json").read_text(encoding="utf-8"))
        self.assertEqual({r["name"]: r["sha256"] for r in manifest}, HASHES)
        self.assertEqual(M.verify(str(self.out)), [])

    def test_wrong_bytes_are_fetched_again_once_then_refused(self):
        self.fetch(Mirror())
        bad = bytes(len(A))                       # an install a bad mirror corrupted: right size, wrong bytes
        (self.out / "tensors" / "mtp.a.bin").write_bytes(bad)
        self.assertEqual(M.verify(str(self.out)), ["mtp.a"])
        err = self.fetch(Mirror())                # fetch runs again: the bad one is fetched again
        self.assertIn("mtp.a: wrong bytes", err)
        self.assertEqual(self.tensor("mtp.a"), A)
        self.assertEqual(M.verify(str(self.out)), [])
        os.remove(self.out / "tensors" / "mtp.b.bin")
        with self.assertRaises(SystemExit) as cm:
            self.fetch(Mirror(wrong={"mtp.b"}))     # a source that keeps sending wrong data
        self.assertIn("is not the checkpoint's", str(cm.exception))
        self.assertFalse((self.out / "tensors" / "mtp.b.bin").exists())

    def test_an_inventory_from_another_revision_is_read_again(self):
        self.fetch(Mirror())
        inv = json.loads((self.out / "mtp-inventory.json").read_text(encoding="utf-8"))
        inv["repo"] = "https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/main/"
        for r in inv["tensors"]:
            r["start"] += 1                        # that revision's ranges: not this one's
            r["end"] += 1
        (self.out / "mtp-inventory.json").write_text(json.dumps(inv), encoding="utf-8")
        src = json.loads((self.out / "tensors" / "source.json").read_text(encoding="utf-8"))
        (self.out / "tensors" / "source.json").write_text(json.dumps(dict(src, repo=inv["repo"])), encoding="utf-8")
        (self.out / "tensors" / "mtp.b.bin").write_bytes(B[:10])     # half a tensor from that revision
        mirror = Mirror()
        self.fetch(mirror)
        self.assertEqual(json.loads((self.out / "mtp-inventory.json").read_text(encoding="utf-8"))["repo"], M.REPO)
        self.assertEqual((self.tensor("mtp.a"), self.tensor("mtp.b")), (A, B))
        fetched = [r for r in mirror.ranges if r[2] - r[1] + 1 in (len(A), len(B))]
        self.assertEqual(fetched, [("model-2.safetensors",) + Mirror.span("model-2.safetensors", "mtp.b")],
                         "mtp.a was right and is kept; mtp.b is fetched whole")

    def test_verify_keeps_its_verdict_and_skips_other_revisions(self):
        self.fetch(Mirror())
        self.assertEqual(M.verify(str(self.out)), [])
        stamps = json.loads((self.out / "tensors" / "verified.json").read_text(encoding="utf-8"))
        self.assertEqual(sorted(stamps), ["mtp.a", "mtp.b"])
        with mock.patch.object(M, "sha256_of", side_effect=AssertionError("hashed an unchanged file")):
            self.assertEqual(M.verify(str(self.out)), [])
        with mock.patch.object(M, "REPO", "https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/main/"):
            (self.out / "tensors" / "mtp.a.bin").write_bytes(b"x")
            self.assertEqual(M.verify(str(self.out)), [])          # --revision: other hashes
        self.assertEqual(M.verify(str(self.out)), ["mtp.a"])
        self.assertEqual(M.verify(str(self.out / "nothing")), [])

    def test_only_preserves_existing_manifest_entries(self):
        mirror = Mirror()
        with mock.patch.object(M.urllib.request, "urlopen", mirror), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            M.fetch(str(self.out), "mtp.a")
            M.fetch(str(self.out), "mtp.b")
        manifest = json.loads((self.out / "mtp-manifest.json").read_text(encoding="utf-8"))
        self.assertEqual({r["name"]: r["sha256"] for r in manifest}, HASHES)
        with mock.patch.object(M.urllib.request, "urlopen", mirror), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            M.fetch(str(self.out), "mtp.a")
        manifest2 = json.loads((self.out / "mtp-manifest.json").read_text(encoding="utf-8"))
        self.assertEqual({r["name"]: r["sha256"] for r in manifest2}, HASHES)


class Gone:
    """urlopen for a repository or revision that does not exist."""

    def __call__(self, req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)


class Recording(Mirror):
    def __init__(self):
        super().__init__()
        self.urls = []

    def __call__(self, req, timeout=None):
        self.urls.append(req.full_url)
        return super().__call__(req, timeout)


class Repository(FetchCase):
    def test_repo_and_revision_name_the_files_read(self):
        for argv, base in ((["--repo", "Org/Other", "--revision", "abc"], "/Org/Other/resolve/abc/"),
                           (["--repo", "Org/Other"], "/Org/Other/resolve/main/"),
                           (["--revision", "abc"], "/%s/resolve/abc/" % M.DEFAULT_REPO),
                           (["--repo", M.DEFAULT_REPO], "/%s/resolve/%s/" % (M.DEFAULT_REPO, M.PINNED_REVISION)),
                           ([], "/%s/resolve/%s/" % (M.DEFAULT_REPO, M.PINNED_REVISION))):
            with self.subTest(argv=argv), mock.patch.multiple(M, REPO=M.PINNED, REVISION=M.PINNED_REVISION, ASKED=False):
                mirror = Recording()
                self.run_main(mirror, "inventory", *argv)
                self.assertTrue(mirror.urls)
                for url in mirror.urls:
                    self.assertTrue(url.startswith(M.HF_ENDPOINT + base), url)
                self.assertEqual(M.pinned(), M.PINNED_REVISION in base)    # the hashes are the pinned revision's
                self.assertEqual(M.ASKED, bool(argv))

    def test_a_missing_asked_repo_or_revision_is_an_error(self):
        for argv, base in ((["--revision", "abc"], "/%s/resolve/abc/" % M.DEFAULT_REPO),
                           (["--repo", M.DEFAULT_REPO], "/%s/resolve/%s/" % (M.DEFAULT_REPO, M.PINNED_REVISION)),
                           (["--repo", "Org/Other"], "/Org/Other/resolve/main/"),
                           (["--repo", "Org/Other", "--revision", "abc"], "/Org/Other/resolve/abc/")):
            with self.subTest(argv=argv), self.assertRaises(SystemExit) as cm:
                self.run_main(Gone(), "fetch", *argv)
            self.assertIn(base, str(cm.exception))                 # the files asked for, not a fallback
            self.assertIn("HTTP 404", str(cm.exception))
            self.assertFalse((self.out / "tensors").exists())

    def test_a_missing_pinned_revision_still_reads_main(self):
        with mock.patch.object(M.urllib.request, "urlopen", Gone()), contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(M.resolve_repo(), M.HF_ENDPOINT + "/%s/resolve/main/" % M.DEFAULT_REPO)
        self.assertIn("is gone", err.getvalue())


    def test_only_a_run_without_repo_and_revision_falls_back_to_main(self):
        """The pinned revision is gone and main is there: the default run reads main, the spelled default repo stops."""
        main_only = Checkpoints({"/%s/resolve/main/" % M.DEFAULT_REPO: checkpoint(b"\x01")})
        with self.assertRaisesRegex(SystemExit, "HTTP 404"):
            self.run_main(main_only, "fetch", "--repo", M.DEFAULT_REPO)
        self.assertFalse(self.out.exists() and os.listdir(self.out))
        with mock.patch.multiple(M, REPO=M.PINNED, REVISION=M.PINNED_REVISION, ASKED=False):
            self.run_main(main_only, "fetch")
            self.assertIn("/resolve/main/", M.REPO)
        self.assertEqual(self.tensor(GU), b"\x01" * 16)


GU, DN = M.EXPERTS


def checkpoint(fill, hidden=4):
    """A checkpoint's files: a draft layer of one expert with this hidden size, every tensor byte `fill`."""
    files = {"model-1.safetensors": shard([(GU, fill * (4 * hidden), [1, 2, hidden]),
                                           (DN, fill * (2 * hidden), [1, hidden, 1])])}
    files["model.safetensors.index.json"] = json.dumps({"weight_map": {GU: "model-1.safetensors",
                                                                       DN: "model-1.safetensors"}}).encode()
    return files


class Checkpoints:
    """urlopen for several checkpoints, by the URL's `/ORG/NAME/resolve/REVISION/`; 404 for any other."""

    def __init__(self, repos):
        self.repos = repos

    def __call__(self, req, timeout=None):
        for base, files in self.repos.items():
            if base in req.full_url:
                body = files[req.full_url.rsplit("/", 1)[1]]
                rng = req.get_header("Range")
                if rng is None:
                    return Response(body, 200, {})
                a, b = map(int, rng.split("=")[1].split("-"))
                return Response(body[a:b + 1], 206, {"Content-Range": "bytes %d-%d/%d" % (a, b, len(body))})
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)


class Identity(FetchCase):
    """Two checkpoints of the same names, shapes and sizes and other bytes, fetched into one directory."""
    A, B = b"\xaa", b"\xbb"

    def setUp(self):
        super().setUp()
        self.both = Checkpoints({"/Org/A/resolve/main/": checkpoint(self.A), "/Org/B/resolve/main/": checkpoint(self.B)})

    def state(self):
        return {str(p.relative_to(self.out)): p.read_bytes() for p in sorted(self.out.rglob("*")) if p.is_file()}

    def assert_is(self, fill):
        self.assertEqual((self.tensor(GU), self.tensor(DN)), (fill * 16, fill * 8))
        manifest = json.loads((self.out / "mtp-manifest.json").read_text(encoding="utf-8"))
        self.assertEqual({r["name"]: r["sha256"] for r in manifest},
                         {GU: hashlib.sha256(fill * 16).hexdigest(), DN: hashlib.sha256(fill * 8).hexdigest()})

    def test_a_refused_checkpoint_writes_nothing(self):
        for cmd in ("inventory", "fetch"):
            with self.subTest(cmd=cmd), self.assertRaisesRegex(SystemExit, "hidden 4, not hidden 8"):
                self.run_main(self.both, cmd, "--repo", "Org/A", "--hidden", "8")
            self.assertFalse(self.out.exists() and os.listdir(self.out))

    def test_a_refused_fetch_keeps_the_directory_and_the_retry_fetches_again(self):
        self.run_main(self.both, "fetch", "--repo", "Org/A", "--hidden", "4")
        self.assert_is(self.A)
        before = self.state()
        with self.assertRaisesRegex(SystemExit, "hidden 4, not hidden 8"):
            self.run_main(self.both, "fetch", "--repo", "Org/B", "--hidden", "8")
        self.assertEqual(self.state(), before)                     # still checkpoint A's, inventory included
        self.run_main(self.both, "fetch", "--repo", "Org/B", "--hidden", "4")
        self.assert_is(self.B)
        self.run_main(self.both, "fetch", "--repo", "Org/A")
        self.assert_is(self.A)

    def test_an_inventory_of_another_checkpoint_does_not_adopt_the_tensor_files(self):
        self.run_main(self.both, "fetch", "--repo", "Org/A")
        self.run_main(self.both, "inventory", "--repo", "Org/B")
        self.run_main(self.both, "fetch", "--repo", "Org/B", "--only", "gate_up")
        self.assertEqual((self.tensor(GU), self.tensor(DN)), (self.B * 16, self.A * 8))
        manifest = json.loads((self.out / "mtp-manifest.json").read_text(encoding="utf-8"))
        self.assertEqual([r["name"] for r in manifest], [GU], "the other file is checkpoint A's: not in B's manifest")
        self.run_main(self.both, "fetch", "--repo", "Org/B")
        self.assert_is(self.B)

    def test_files_of_an_unknown_checkpoint_are_fetched_again(self):
        self.run_main(self.both, "fetch", "--repo", "Org/A")
        os.remove(self.out / "tensors" / "source.json")
        (self.out / "tensors" / (DN + ".bin")).write_bytes(b"\xcc" * 8)
        (self.out / "tensors" / (GU + ".bin")).write_bytes(b"\xcc" * 5)   # a partial file is not resumed either
        self.run_main(self.both, "fetch", "--repo", "Org/A")
        self.assert_is(self.A)


class Geometry(FetchCase):
    GU, DN = "mtp.layers.0.mlp.experts.gate_up_proj", "mtp.layers.0.mlp.experts.down_proj"

    def rows(self, gate_up, down):
        return [dict(name=self.GU, shape=gate_up), dict(name=self.DN, shape=down)]

    def test_geometry_is_read_from_the_expert_shapes(self):
        self.assertEqual(M.geometry(self.rows([512, 1280, 2560], [512, 2560, 640])), (512, 640, 2560))
        self.assertEqual(M.geometry(self.rows([256, 1024, 2048], [256, 2048, 512])), (256, 512, 2048))
        for rows in (self.rows([256, 1024, 2048], [512, 2560, 640]), self.rows([256, 1024], [256, 2048, 512]), []):
            self.assertIsNone(M.geometry(rows))

    def test_another_hidden_size_is_refused(self):
        rows = self.rows([512, 1280, 2560], [512, 2560, 640])
        M.check_hidden(rows, None)
        M.check_hidden(rows, 2560)
        with self.assertRaisesRegex(SystemExit, "hidden 2560, not hidden 2048"):
            M.check_hidden(rows, 2048)
        with self.assertRaisesRegex(SystemExit, "no draft layer expert tensors"):
            M.check_hidden([], 2048)

    def test_fetch_stops_before_reading_a_tensor(self):
        gu, dn = bytes(2 * 4 * 64 * 2), bytes(2 * 64 * 2 * 2)
        files = {"model-1.safetensors": shard([(self.GU, gu, [2, 4, 64]), (self.DN, dn, [2, 64, 2])])}
        index = json.dumps({"weight_map": {self.GU: "model-1.safetensors", self.DN: "model-1.safetensors"}}).encode()
        mirror = Mirror()
        with mock.patch.dict(FILES, files, clear=True), mock.patch(__name__ + ".INDEX", index), \
                mock.patch.object(M.urllib.request, "urlopen", mirror), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaisesRegex(SystemExit, "hidden 64, not hidden 128"):
                M.fetch(str(self.out), None, 128)
            self.assertFalse((self.out / "tensors").exists())
            self.assertFalse([r for r in mirror.ranges if r[2] - r[1] + 1 in (len(gu), len(dn))])
            M.fetch(str(self.out), None, 64)
        manifest = json.loads((self.out / "mtp-manifest.json").read_text(encoding="utf-8"))
        self.assertEqual({r["name"]: r["shape"] for r in manifest}, {self.GU: [2, 4, 64], self.DN: [2, 64, 2]})


class Pinned(unittest.TestCase):
    def test_every_tensor_has_a_hash(self):
        self.assertEqual(len(M.SHA256), 31)
        for name, h in M.SHA256.items():
            self.assertTrue(name.startswith("mtp."))
            self.assertRegex(h, "^[0-9a-f]{64}$")
        self.assertIn(M.PINNED_REVISION, M.PINNED)


if __name__ == "__main__":
    unittest.main()
