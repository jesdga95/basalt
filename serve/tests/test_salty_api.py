"""The console chat's read-only routes: /api/docs/search, /api/docs/read and /api/salty/config."""
import json
import math
import os
import re
import tempfile
import unittest
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from serve import ROOT
from serve.frontend import ChatTemplate
from serve.config import settings_view
from serve.docs_api import LOW, SKIP, TOP, _snippet, query_terms, READ_CAP, DocsError, DocsIndex, split_sections
from serve.handler import serve
from serve.service import Service
from serve.tests.test_server import CTX, RecordingEngine
from serve.util.text import ByteTokenizer

DOC = "# Title\nintro words\n\n## Alpha\nalpha body zebra\n\n### Deep\ndeep body\n\n## Beta\nbeta body\n\n```\n# not a heading\n```\n"


def _reference_search(base: Path, query: str) -> list[dict]:
    """Brute-force regex BM25 reference for equivalence testing."""
    terms = query_terms(query)
    if not terms:
        raise DocsError(400, "q is empty: give words to search for")
    sections = []
    for p in sorted(base.rglob("*.md")):
        rel_parts = p.relative_to(base).parts
        if rel_parts[0] in SKIP and len(rel_parts) > 1 or not p.is_file():
            continue
        rel = p.relative_to(base).as_posix()
        title = p.stem
        for s in split_sections(p.read_text("utf-8", errors="replace")):
            if s["level"] == 1 and title == p.stem:
                title = s["heading"]
            heading = s["heading"] or title
            sections.append({"path": rel, "heading": heading, "body": s["body"],
                             "hay": heading.lower(), "text": s["body"].lower(), "file": rel.lower(),
                             "words": len(s["body"].split()) + 1})
    n = len(sections)
    avg = sum(s["words"] for s in sections) / max(n, 1)
    pats = {t: re.compile(r"(?<![\w-])" + re.escape(t) + r"(?!_)") for t in terms}
    idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5))
           for t in terms for df in [sum(bool(pats[t].search(s["hay"]) or pats[t].search(s["text"])
                                              or pats[t].search(s["file"])) for s in sections)]}
    scored = []
    for s in sections:
        score = 0.0
        for t in terms:
            p = pats[t]
            tf = len(p.findall(s["text"])) + 6 * bool(p.search(s["hay"])) + 3 * bool(p.search(s["file"]))
            if not tf:
                continue
            score += idf[t] * tf * 2.2 / (tf + 1.2 * (0.7 + 0.3 * s["words"] / avg))
        if s["path"].startswith("changelog/"):
            score *= 0.5
        if score:
            scored.append((s["path"].startswith(LOW), -score, s["path"], s["heading"], s))
    scored.sort(key=lambda x: x[:4])
    return [{"path": s["path"], "heading": s["heading"], "snippet": _snippet(s["body"], terms)}
            for *_, s in scored[:TOP]]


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

    def test_empty_docs_dir(self):
        empty = Path(self.tmp.name) / "empty_docs"
        (empty / "community").mkdir(parents=True)
        (empty / "community" / "ignored.md").write_text("# Ignored\nalpha\n")
        idx = DocsIndex(empty)
        self.assertEqual(idx.search("alpha"), [])
        with self.assertRaises(DocsError) as e:
            idx.search("---")
        self.assertEqual(e.exception.status, 400)

    def test_bm25_equivalence_and_invalidation(self):
        root = Path(self.tmp.name) / "equiv"
        for sub in ("community", "img", "assets", "changelog", "sub/community", "sub/changelog", "dir.md"):
            (root / sub).mkdir(parents=True)
        (root / "community" / "skip.md").write_text("# Skip\npeer caching --gpu-mode\n")
        (root / "img" / "skip.md").write_text("# Skip\npeer\n")
        (root / "assets" / "skip.md").write_text("# Skip\npeer\n")
        (root / "community.md").write_text("# Community guide\npeer guide for community runs\n")
        (root / "sub" / "community" / "nested.md").write_text("# Nested\npeer nested community note\n")
        (root / "dir.md" / "inside.md").write_text("# Inside\ninside directory ending with md\n")
        (root / "cache-guide.md").write_text(
            "# Caching Options\ncaches cacheable cached --gpu-mode ---gpu-mode disk_kv_in_files _disk_kv\n\n"
            "## BareHeading\n\n"
            "## Duplicate\nalpha beta\n\n"
            "## Duplicate\nalpha gamma\n"
        )
        (root / "peer-mode.md").write_text("# Peer to Peer\nuse --gpu-mode peer and gpu-mode tensor with ple-io\n")
        (root / "changelog" / "0.7.0.md").write_text("# 0.7.0\npeer caching --gpu-mode disk_kv_in_files\n")
        (root / "sub" / "changelog" / "note.md").write_text("# Sublog\npeer caching\n")

        idx = DocsIndex(root)
        queries = [
            "peer",
            "gpu-mode",
            "--gpu-mode",
            "gpu-mode peer",
            "ple-io",
            "disk_kv",
            "disk_kv_in_files",
            "caching",
            "caches",
            "cach",
            "bareheading",
            "alpha",
            "community",
            "inside",
            "what is",
            "peer caching --gpu-mode",
            "nonexistent_term",
        ]
        for q in queries:
            with self.subTest(phase="initial", q=q):
                self.assertEqual(idx.search(q), _reference_search(root, q))

        # Add a new file
        added = root / "added.md"
        added.write_text("# Added\nquantum_token caching peer\n")
        for q in ("quantum_token", "caching", "peer"):
            with self.subTest(phase="add", q=q):
                self.assertEqual(idx.search(q), _reference_search(root, q))

        # Edit an existing file
        added.write_text("# Added Updated\nrevised_token caching\n")
        os.utime(added, ns=(1, added.stat().st_mtime_ns + 5_000_000_000))
        for q in ("quantum_token", "revised_token", "caching"):
            with self.subTest(phase="edit", q=q):
                self.assertEqual(idx.search(q), _reference_search(root, q))

        # Delete the file
        added.unlink()
        for q in ("revised_token", "caching", "peer"):
            with self.subTest(phase="delete", q=q):
                self.assertEqual(idx.search(q), _reference_search(root, q))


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

    def test_questions_find_their_section(self):
        from serve.docs_api import INDEX
        asked = [
            ("Which model should I run on my card?", "models/qwen4-35b-a3b.md", "Memory and cards"),
            ("How can I tell when the model has finished loading?", "running.md", "Start-up"),
            ("Which KV format should I use for Qwen4-35B-A3B?", "models/qwen4-35b-a3b.md", "KV cache formats"),
            ("How do I turn speculative drafting off?", "configuration/index.md", "Drafting"),
            ("What settings should I use for a low-VRAM card?", "configuration/examples.md", "A low-VRAM card"),
            ("Is my decode speed normal or is something slow?", "models/", "Speed"),   # names no model: any model's Speed section
        ]
        for q, path, heading in asked:
            with self.subTest(q=q):
                found = [(x["path"], x["heading"]) for x in INDEX.search(q)]
                if path.endswith("/"):
                    self.assertTrue(any(p.startswith(path) and p.endswith(".md") and h == heading for p, h in found), found)
                else:
                    self.assertIn((path, heading), found)

    def test_low_pages_rank_last(self):
        from serve.docs_api import INDEX
        hits = [x["path"].startswith(LOW) for x in INDEX.search("kv cache")]
        self.assertEqual(hits, sorted(hits))

    def test_equivalence_with_reference(self):
        docs = ROOT / "docs"
        idx = DocsIndex(docs)
        queries = [
            "peer",
            "gpu-mode peer",
            "--kv fp8",
            "kv cache fp8",
            "max-running",
            "what is Basalt",
            "what is",
            "disk_kv_in_files",
            "ple-io",
            "changelog 0.7",
            "caching",
            "a",
            "nonexistentxyzzy",
        ]
        for q in queries:
            with self.subTest(q=q):
                self.assertEqual(idx.search(q), _reference_search(docs, q))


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
        self.assertLessEqual(len(body["results"]), TOP)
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
        self.assertEqual(self.get("/api/salty/config")[0], 409)            # nothing recorded (a server records it at start)
        # The path may contain the same text as a redacted option.
        with tempfile.TemporaryDirectory(suffix="-s8") as d:
            path = os.path.join(d, "basalt.json")
            with open(path, "w") as f:
                f.write('{"version": 2, // a comment\n "server": {"port": 9000, "api-key": "s1"},'
                        ' "engine": {"kv": "int8", "hf-token": "s2", "apiKey": "s3"},'
                        ' "models": [{"model": "/m/x.gguf", "alias": "a", "max-tokens": 5, "password": "s4",'
                        ' "nested": {"secret": "s5", "keep": [{"token": "s6", "n": 1}]}}]}')
            self.svc.settings_view = settings_view(path, ["--config", path, "--api-key", "s7", "--host", "0.0.0.0",
                                                          "--api-key=s8", "--hf-token", "s9", "--max-running", "4"])
            code, body = self.get("/api/salty/config")
        self.assertEqual(code, 200)
        self.assertEqual(body, {"config_path": path, "command_line": ["--config", path, "--host", "0.0.0.0", "--max-running", "4"],
                                "config": {"version": 2, "server": {"port": 9000}, "engine": {"kv": "int8"},
                                           "models": [{"model": "/m/x.gguf", "alias": "a", "max-tokens": 5,
                                                       "nested": {"keep": [{"n": 1}]}}]}})
        # no config file: the command line alone
        self.svc.settings_view = settings_view(None, ["--model", "/m/x.gguf", "--api-key", "s1", "--kv", "int8"])
        self.assertEqual(self.get("/api/salty/config"), (200, {"command_line": ["--model", "/m/x.gguf", "--kv", "int8"]}))

    def test_auth(self):
        self.svc.api_key = "secret"
        self.svc.settings_view = {"command_line": []}
        for p in ("/api/docs/search?q=peer", "/api/docs/read?path=running.md", "/api/salty/config"):
            with self.subTest(path=p):
                self.assertEqual(self.get(p)[0], 401)
                self.assertEqual(self.get(p, {"Authorization": "Bearer secret"})[0], 200)


if __name__ == "__main__":
    unittest.main()
