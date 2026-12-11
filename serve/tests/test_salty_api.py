"""The console chat's read-only routes: /api/docs/search, /api/docs/read and /api/salty/config."""
import json
import os
import tempfile
import unittest
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from serve import ROOT
from serve.frontend import ChatTemplate
from serve.docs_api import query_terms, READ_CAP, DocsError, DocsIndex, split_sections
from serve.handler import serve
from serve.service import Service
from serve.tests.test_server import CTX, RecordingEngine
from serve.util.text import ByteTokenizer

DOC = "# Title\nintro words\n\n## Alpha\nalpha body zebra\n\n### Deep\ndeep body\n\n## Beta\nbeta body\n\n```\n# not a heading\n```\n"


class Sections(unittest.TestCase):
    def test_split_and_fences(self):
        s = split_sections(DOC)
        self.assertEqual([x["heading"] for x in s], ["Title", "Alpha", "Deep", "Beta"])
        self.assertEqual([x["level"] for x in s], [1, 2, 3, 2])
        self.assertIn("not a heading", s[3]["body"])


class Index(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name) / "docs"
        (self.base / "community").mkdir(parents=True)
        (self.base / "sub").mkdir()
        (self.base / "a.md").write_text(DOC)
        (self.base / "sub" / "b.md").write_text("# Other\n\nzebra zebra\n")
        (self.base / "community" / "c.md").write_text("# Hidden\nzebra\n")
        (Path(self.tmp.name) / "secret.md").write_text("# Secret\n")
        (self.base / "link.md").symlink_to(Path(self.tmp.name) / "secret.md")
        self.idx = DocsIndex(self.base)

    def test_search_ranks_by_words_matched_and_heading_weight(self):
        r = self.idx.search("alpha zebra")
        self.assertEqual((r[0]["path"], r[0]["heading"]), ("a.md", "Alpha"))         # both words beat one
        self.assertIn(("sub/b.md", "Other"), [(x["path"], x["heading"]) for x in r])  # one word is enough to be listed
        self.assertEqual(self.idx.search("ZEBRA"), self.idx.search("zebra"))
        self.assertNotIn("community/c.md", [x["path"] for x in self.idx.search("zebra")])
        self.assertEqual(self.idx.search("alpha")[0]["heading"], "Alpha")        # a heading hit ranks first
        with self.assertRaises(DocsError) as e:
            self.idx.search("  ")
        self.assertEqual(e.exception.status, 400)

    def test_forgiving_query(self):
        self.assertEqual(query_terms("What is the zebras overview?"), ["zebra", "overview"])
        self.assertEqual(query_terms("what is"), ["what", "is"])                     # all filler: keep it all
        self.assertEqual(query_terms("gpu-mode peer"), ["gpu-mode", "peer"])
        self.assertEqual(self.idx.search("whats a zebras")[0]["path"], "sub/b.md")

    def test_index_follows_mtime(self):
        self.assertEqual(self.idx.search("gamma"), [])
        p = self.base / "a.md"
        p.write_text(DOC + "\n## Gamma\nwords\n")
        os.utime(p, ns=(1, p.stat().st_mtime_ns + 5_000_000_000))
        self.assertEqual(self.idx.search("gamma")[0]["heading"], "Gamma")

    def test_read_page_and_section(self):
        self.assertEqual(self.idx.read("a.md")["content"], DOC)
        r = self.idx.read("a.md", "alpha")["content"]
        self.assertTrue(r.startswith("## Alpha") and "### Deep" in r and "deep body" in r and "Beta" not in r)
        self.assertEqual(self.idx.read("a.md", "## DEEP")["content"].strip(), "### Deep\ndeep body")
        with self.assertRaises(DocsError) as e:
            self.idx.read("a.md", "nope")
        self.assertEqual(e.exception.status, 404)

    def test_read_refuses(self):
        for bad in ("../secret.md", "/etc/passwd", "a.txt", "", "link.md", "sub/../../secret.md", "community/c.md", "nope.md", "a.md\x00.md"):
            with self.subTest(path=bad), self.assertRaises(DocsError) as e:
                self.idx.read(bad)
            self.assertEqual(e.exception.status, 400)

    def test_read_cap(self):
        (self.base / "big.md").write_text("# Big\n" + "x" * 40000)
        r = self.idx.read("big.md")
        self.assertTrue(r["truncated"] and len(r["content"]) < READ_CAP + 200 and "truncated" in r["content"])

    def test_missing_docs(self):
        gone = DocsIndex(Path(self.tmp.name) / "nope")
        for call in (lambda: gone.search("x"), lambda: gone.read("a.md")):
            with self.assertRaises(DocsError) as e:
                call()
            self.assertEqual((e.exception.status, e.exception.message), (503, "docs not found"))


class RealDocs(unittest.TestCase):
    def test_ranking(self):
        from serve.docs_api import INDEX
        top = lambda q: [(x["path"], x["heading"]) for x in INDEX.search(q)]
        self.assertIn(("configuration/gpus.md", "Peer mode"), top("peer"))
        self.assertIn("configuration/gpus.md", [p for p, _ in top("gpu-mode peer")[:3]])
        self.assertEqual(top("kv cache fp8")[0], ("configuration/index.md", "Context and KV cache"))
        self.assertEqual(top("max-running")[0], ("configuration/index.md", "Slots"))
        for q in ("what is Basalt", "whats basalt", "who founded basalt"):
            self.assertEqual(top(q)[0][0], "about.md", q)
        self.assertTrue(all(len(x["snippet"]) <= 310 for x in INDEX.search("kv")))
        self.assertFalse(any(p.startswith(("community/", "img/", "assets/")) for q in ("peer", "kv", "run") for p, _ in top(q)))


class Routes(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(RecordingEngine(tok, "hi", max_context=CTX), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.shutdown)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def get(self, path, headers=None):
        try:
            with urllib.request.urlopen(urllib.request.Request(self.base + path, headers=headers or {}), timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_search_and_read(self):
        code, body = self.get("/api/docs/search?q=" + urllib.parse.quote("gpu-mode peer"))
        self.assertEqual(code, 200)
        self.assertLessEqual(len(body["results"]), 5)
        self.assertEqual(set(body["results"][0]), {"path", "heading", "snippet"})
        code, body = self.get("/api/docs/read?path=configuration/gpus.md&section=Peer%20mode")
        self.assertEqual(code, 200)
        self.assertTrue(body["content"].startswith("## Peer mode"))
        self.assertEqual(self.get("/api/docs/search?q=")[0], 400)
        self.assertEqual(self.get("/api/docs/read?path=..%2Fserve%2Fserver.py")[0], 400)
        self.assertEqual(self.get("/api/docs/read?path=%2Fetc%2Fpasswd")[0], 400)
        self.assertEqual(self.get("/api/docs/read?path=running.md&section=zzz")[0], 404)

    def test_docs_missing_is_503(self):
        from serve import docs_api
        old = docs_api.INDEX.base
        docs_api.INDEX.base = Path("/nonexistent/docs")
        self.addCleanup(setattr, docs_api.INDEX, "base", old)
        code, body = self.get("/api/docs/search?q=peer")
        self.assertEqual((code, body["error"]["message"]), (503, "docs not found"))
        self.assertEqual(self.get("/api/docs/read?path=running.md")[0], 503)

    def test_config(self):
        self.assertEqual(self.get("/api/salty/config")[0], 409)            # not started from a config file
        entries = [{"model": "/m/other.gguf"}, {"model": "/m/x.gguf", "alias": self.svc.model, "kv": "fp8", "max-context": 4096, "api-key": "s3"}]
        self.svc.api_key = ""
        self.svc.config_entries = entries
        code, body = self.get("/api/salty/config")
        self.assertEqual(code, 200)
        self.assertEqual(body["entry"], {"model": "/m/x.gguf", "alias": self.svc.model, "kv": "fp8", "max-context": 4096})
        self.svc.config_entries = [{"model": "/m/other.gguf"}]
        self.assertEqual(self.get("/api/salty/config")[0], 409)

    def test_unloaded_is_409(self):
        self.svc.config_entries = [{"model": "x", "alias": self.svc.model}]
        self.svc.loaded = lambda: False
        code, body = self.get("/api/salty/config")
        self.assertEqual((code, body["error"]["message"]), (409, "no model is loaded"))

    def test_auth(self):
        self.svc.api_key = "secret"
        self.svc.config_entries = [{"model": "x", "alias": self.svc.model}]
        for p in ("/api/docs/search?q=peer", "/api/docs/read?path=running.md", "/api/salty/config"):
            with self.subTest(path=p):
                self.assertEqual(self.get(p)[0], 401)
                self.assertEqual(self.get(p, {"Authorization": "Bearer secret"})[0], 200)


if __name__ == "__main__":
    unittest.main()
