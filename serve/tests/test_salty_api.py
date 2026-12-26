"""The console chat's routes: /api/docs/search, /api/docs/read, /api/salty/config, and the config changes Salty proposes and
a person saves (/api/salty/propose, /api/salty/save)."""
import json
import math
import os
import re
import tempfile
import unittest
from unittest import mock
import http.client
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from serve import ROOT
from serve.frontend import ChatTemplate
from serve.config import settings_view
from serve.config_edit import ConfigEditor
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
        bad = ["../secret.md", "/etc/passwd", "a.txt", "", "sub/../../secret.md", "community/c.md", "nope.md", "a.md\x00.md"]
        try:
            (self.base / "link.md").symlink_to(Path(self.tmp.name) / "secret.md")
            bad.append("link.md")
        except OSError:
            pass                                        # Windows without the symlink permission: the escaping-link case is left out
        for bad_path in bad:
            with self.subTest(path=bad_path), self.assertRaises(DocsError) as e:
                self.idx.read(bad_path)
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
                        ' "engine": {"kv": "int8", "hf-token": "s2", "apiKey": "s3", "turn-token": 7},'
                        ' "models": [{"model": "/m/x.gguf", "alias": "a", "max-tokens": 5, "password": "s4",'
                        ' "nested": {"secret": "s5", "keep": [{"token": "s6", "n": 1}]}}]}')
            self.svc.settings_view = settings_view(path, ["--config", path, "--api-key", "s7", "--host", "0.0.0.0",
                                                          "--api-key=s8", "--hf-token", "s9", "--max-running", "4"])
            code, body = self.get("/api/salty/config")
        self.assertEqual(code, 200)
        self.assertEqual(body, {"config_path": path, "command_line": ["--config", path, "--api-key", "(hidden)", "--host", "0.0.0.0", "--api-key=(hidden)",
                                                                     "--hf-token", "(hidden)", "--max-running", "4"],
                                "config": {"version": 2, "server": {"port": 9000, "api-key": "(hidden)"}, "engine": {"kv": "int8", "hf-token": "(hidden)", "apiKey": "(hidden)", "turn-token": 7},
                                           "models": [{"model": "/m/x.gguf", "alias": "a", "max-tokens": 5, "password": "(hidden)",
                                                       "nested": {"secret": "(hidden)", "keep": [{"token": "(hidden)", "n": 1}]}}]}})
        # no config file: the command line alone
        self.svc.settings_view = settings_view(None, ["--model", "/m/x.gguf", "--api-key", "s1", "--kv", "int8"])
        self.assertEqual(self.get("/api/salty/config"), (200, {"command_line": ["--model", "/m/x.gguf", "--api-key", "(hidden)", "--kv", "int8"]}))

    def test_auth(self):
        self.svc.api_key = "secret"
        self.svc.settings_view = {"command_line": []}
        for p in ("/api/docs/search?q=peer", "/api/docs/read?path=running.md", "/api/salty/config"):
            with self.subTest(path=p):
                self.assertEqual(self.get(p)[0], 401)
                self.assertEqual(self.get(p, {"Authorization": "Bearer secret"})[0], 200)


CONFIG = '{\n  "version": 2,\n  "models": [{ "model": "m.basalt", "alias": "a" }],\n  "engine": { "kv": "fp8" } // s3cret\n}\n'
CHANGE = {"target": "engine", "changes": {"kv": "int8"}}


class Changes(unittest.TestCase):
    """Who may propose and save, each rule on its own. The socket peer is this machine unless `peer` says otherwise."""

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name) / "basalt_config.json"
        self.path.write_text(CONFIG)
        out = mock.patch("builtins.print")
        out.start()
        self.addCleanup(out.stop)

    def start(self, web_port=None, **shared):
        tok = ByteTokenizer()
        svc = Service(RecordingEngine(tok, "hi", max_context=CTX), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        svc.settings_view = settings_view(str(self.path), [])
        svc.config_editor = ConfigEditor(str(self.path), ["--mock-engine", "--config", str(self.path)])
        for k, v in shared.items():
            setattr(svc, k, v)
        httpd = serve(svc, port=0, web_port=web_port)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.httpd, self.port = httpd, (httpd.web if web_port is not None else httpd).server_address[1]
        self.own = f"127.0.0.1:{self.port}"

    def post(self, path, body, drop=(), peer=None, port=None, **headers):
        """A POST with the headers this server's own page sends, changed by `headers` (_ is -) and without `drop`."""
        send = {"Host": self.own, "Origin": f"http://{self.own}", "Content-Type": "application/json",
                "Sec-Fetch-Site": "same-origin", **{k.replace("_", "-"): v for k, v in headers.items()}}
        c = http.client.HTTPConnection("127.0.0.1", port or self.port, timeout=10)
        real = "serve.security.peer_of"
        with mock.patch(real, return_value=peer) if peer else mock.patch(real, side_effect=lambda a: str(a[0])):
            c.putrequest("POST", path, skip_host=True, skip_accept_encoding=True)
            for k, v in send.items():
                if k not in drop:
                    c.putheader(k, v)
            data = json.dumps(body).encode()
            c.putheader("Content-Length", str(len(data)))
            c.endheaders(data)
            r = c.getresponse()
            text = r.read()
        c.close()
        self.cors = r.getheader("Access-Control-Allow-Origin")
        return r.status, json.loads(text)

    def propose(self, **kw):
        return self.post("/api/salty/propose", CHANGE, **kw)

    def revision(self):
        return self.httpd_editor().propose("engine", {"kv": "int8"}, True)["revision"]

    def httpd_editor(self):
        return self.httpd.router.shared.config_editor

    def save(self, **kw):
        return self.post("/api/salty/save", {**CHANGE, "revision": self.revision()}, **kw)

    def refused(self, code=403, **kw):
        """Save is refused, the file is untouched, and a proposal offers no save."""
        got = self.save(**kw)
        self.assertEqual(got[0], code, got)
        self.assertEqual(self.path.read_text(), CONFIG)
        code, body = self.propose(**kw)
        self.assertNotIn("s3cret", json.dumps(body))
        self.assertNotIn("revision", body)
        return code, body

    def test_the_page_on_this_machine(self):
        self.start()
        code, p = self.propose()
        self.assertEqual((code, p["changes"]), (200, [{"key": "kv", "from": "fp8", "to": "int8"}]))
        self.assertIsNone(self.cors)
        self.assertEqual(self.path.read_text(), CONFIG)
        code, done = self.post("/api/salty/save", {**CHANGE, "revision": p["revision"]})
        self.assertEqual((code, done["status"], done["backup"]), (200, "saved", "basalt_config.prev.json"))
        self.assertEqual(self.path.read_text(), CONFIG.replace("fp8", "int8"))
        # the running settings and the file, side by side
        with urllib.request.urlopen(f"http://{self.own}/api/salty/config", timeout=10) as r:
            view = json.loads(r.read())
        self.assertEqual((view["config"]["engine"], view["config_on_disk"]["engine"]), ({"kv": "fp8"}, {"kv": "int8"}))
        # neither the file nor its backup is served
        for name in ("basalt_config.prev.json", "basalt_config.json", "web/basalt_config.prev.json", "web/../basalt_config.prev.json"):
            with self.assertRaises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(f"http://{self.own}/{name}", timeout=10)
            self.assertEqual(e.exception.code, 404)
            e.exception.close()

    def test_localhost_names(self):
        self.start()
        for host in ("localhost", "[::1]"):
            self.assertIn("revision", self.propose(Host=f"{host}:{self.port}", Origin=f"http://{host}:{self.port}")[1])

    LAN = "192.168.1.5:8080"                         # the server as its private network calls it

    def from_lan(self, peer="192.168.1.20", host=LAN, **headers):
        return {"peer": peer, "Host": host, "Origin": f"http://{host}", **headers}

    def test_the_private_network_without_a_key(self):
        for peer in ("10.0.0.7", "172.16.0.1", "172.31.255.254", "192.168.1.20", "169.254.3.4", "::ffff:192.168.1.20", "fd12:3456::7",
                     "fe80::1", "fe80::1%eth0"):
            with self.subTest(peer=peer):
                self.start()
                self.path.write_text(CONFIG)
                self.assertIn("revision", self.propose(**self.from_lan(peer))[1])
                self.assertEqual(self.save(**self.from_lan(peer))[0], 200)
                self.assertEqual(self.path.read_text(), CONFIG.replace("fp8", "int8"))

    def test_other_addresses_without_a_key(self):
        self.start()
        for peer in ("8.8.8.8", "172.15.0.1", "172.32.0.1", "192.169.0.1", "100.64.0.1", "100.127.9.9", "11.0.0.1", "169.253.0.1", "0.0.0.0",
                     "::ffff:8.8.8.8", "::ffff:100.64.0.1", "2001:db8::1", "2a00:1450::1", "fe00::1", "fec0::1", "64:ff9b::c0a8:114", "::", "x"):
            with self.subTest(peer=peer):
                code, p = self.refused(**self.from_lan(peer))
                self.assertEqual((code, p["paste"], p["add"]), (200, "remote", '"kv": "int8"'))

    def test_a_proxy_on_the_private_network(self):
        self.start()
        for header in ("X-Forwarded-For", "X-Forwarded-Host", "Forwarded", "Via", "CF-Connecting-IP", "X-Real-IP"):
            with self.subTest(header=header):
                self.assertEqual(self.refused(**self.from_lan(**{header: "192.168.1.9"}))[1]["paste"], "remote")

    def test_the_private_network_by_name(self):
        """An address or a name the server answers to; any other name is a page that points its own here (DNS rebinding)."""
        for setup in ({}, {"allowed_hosts": ["*"]}, {"allowed_hosts": ["box.lan", ".home.arpa"]}):
            self.start(**setup)
            named = "box.lan" in setup.get("allowed_hosts", ())
            for host, ok in (("192.168.1.5", True), ("[fd12::5]", True), ("localhost", True), ("box.lan", named), ("a.home.arpa", named),
                             ("evil.example", False), ("192.168.1.5.evil.example", False), ("box.lan.evil.example", False)):
                with self.subTest(setup=setup, host=host):
                    self.path.write_text(CONFIG)
                    kw = self.from_lan(host=f"{host}:8080")
                    if ok:
                        self.assertEqual(self.save(**kw)[0], 200)
                    else:
                        self.assertEqual(self.save(**kw)[0], 403)
                        self.assertEqual(self.path.read_text(), CONFIG)

    def test_another_site_on_the_private_network(self):
        self.start(cors_origins=["*"], trusted_origins=["http://nas.lan"])
        for origin in ("https://evil.example", "http://nas.lan", "http://192.168.1.5", "http://192.168.1.6:8080", "null", ""):
            with self.subTest(origin=origin):
                self.refused(**self.from_lan(Origin=origin))
        self.refused(**self.from_lan(Sec_Fetch_Site="cross-site"))
        self.refused(drop=("Origin",), **self.from_lan())
        self.refused(415, **self.from_lan(Content_Type="text/plain"))

    def test_with_a_key_the_private_network_needs_it(self):
        self.start(api_key="k")
        self.refused(401, **self.from_lan())
        self.assertEqual(self.save(**self.from_lan(Authorization="Bearer k"))[0], 200)

    def test_what_the_private_network_may_not_change(self):
        self.start()
        code, got = self.post("/api/salty/propose", {"target": "server", "changes": {"host": "0.0.0.0"}}, **self.from_lan())
        self.assertEqual(code, 400)
        self.assertIn("can't be changed", got["error"]["message"])

    def test_with_a_key_the_holder_may_save_from_anywhere(self):
        self.start(api_key="k")
        self.refused(401)
        self.refused(401, Authorization="Bearer wrong")
        lan = "box.lan:8080"
        # behind a proxy that keeps the Host, on https
        code, _ = self.save(Authorization="Bearer k", peer="192.168.1.20", Host=lan, Origin=f"https://{lan}", X_Forwarded_For="1.2.3.4")
        self.assertEqual(code, 200)

    def test_with_a_key_other_sites_still_may_not(self):
        self.start(api_key="k", cors_origins=["*"])
        self.assertEqual(self.refused(Authorization="Bearer k", Origin="https://evil.example")[0], 403)
        self.assertEqual(self.refused(Authorization="Bearer k", drop=("Origin",))[0], 403)

    def test_a_reverse_proxy_without_a_key(self):
        self.start()
        for header in ("X-Forwarded-For", "Forwarded", "Via", "CF-Connecting-IP", "X-Real-IP"):
            with self.subTest(header=header):
                self.assertEqual(self.refused(**{header: "1.2.3.4"})[1]["paste"], "remote")
        # one that names itself to the server as this machine: the browser's Origin is the public name
        self.refused(Origin="https://chat.example.com", Sec_Fetch_Site="same-origin")

    def test_another_site(self):
        self.start(cors_origins=["*"], allowed_hosts=["*"])
        for origin in ("https://evil.example", "null", f"http://localhost:{self.port + 1}", "http://127.0.0.1", "file://", "app://x",
                       f"http://localhost:{self.port}", ""):
            with self.subTest(origin=origin):
                self.refused(Origin=origin)
        self.refused(415, Content_Type="text/plain")                     # a form
        self.refused(Sec_Fetch_Site="cross-site")
        self.refused(Sec_Fetch_Site="same-site")
        self.refused(drop=("Origin", "Sec-Fetch-Site"))                  # not a page
        self.assertIsNone(self.cors)

    def test_a_preflight_grants_nothing(self):
        self.start(cors_origins=["*"])
        req = urllib.request.Request(f"http://{self.own}/api/salty/save", method="OPTIONS",
                                     headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
        with urllib.request.urlopen(req, timeout=10) as r:
            self.assertIsNone(r.getheader("Access-Control-Allow-Origin"))

    def test_dns_rebinding(self):
        self.start()
        evil = f"evil.example:{self.port}"                               # the page's own name, now pointing here
        self.refused(Host=evil, Origin=f"http://{evil}")
        self.start(allowed_hosts=["*"])                                  # the Host check is off: still not local
        evil = f"evil.example:{self.port}"
        self.assertEqual(self.refused(Host=evil, Origin=f"http://{evil}")[1]["paste"], "remote")

    def test_split_ports(self):
        self.start(web_port=0)
        self.assertEqual(self.post("/api/salty/propose", CHANGE, port=self.httpd.server_address[1])[0], 404)
        self.assertEqual(self.save()[0], 200)

    def test_a_conflict_answers_with_the_change_against_the_new_file(self):
        self.start()
        old = self.revision()
        self.path.write_text(CONFIG.replace('"kv": "fp8"', '"kv": "nvfp4"'))
        body = {**CHANGE, "revision": old}
        code, got = self.post("/api/salty/save", body)
        self.assertEqual(code, 409)
        self.assertEqual(got["proposal"]["changes"], [{"key": "kv", "from": "nvfp4", "to": "int8"}])
        self.assertNotEqual(got["proposal"]["revision"], old)
        self.path.write_text(CONFIG.replace("fp8", "int8"))              # someone made the same change
        code, got = self.post("/api/salty/save", body)
        self.assertEqual((code, "proposal" in got), (409, False))

    def test_adding_and_removing_a_model(self):
        self.start()
        for body in ({"target": "new", "changes": {"model": "n.basalt", "alias": "n"}}, {"target": "a", "remove": True}):
            code, p = self.post("/api/salty/propose", body)
            self.assertEqual(code, 200)
            self.assertEqual(self.post("/api/salty/save", {**body, "revision": p["revision"]})[0], 200)
        self.assertEqual(self.path.read_text(), CONFIG.replace('{ "model": "m.basalt", "alias": "a" }', '{ "model": "n.basalt", "alias": "n" }'))
        self.assertEqual(self.post("/api/salty/propose", {"target": "n", "remove": "yes"})[0], 400)

    def test_what_only_a_person_changes_is_refused_from_everywhere(self):
        self.start(api_key="k")
        lan = {"Authorization": "Bearer k", "peer": "192.168.1.20", "Host": "box.lan", "Origin": "http://box.lan"}
        for target, changes in (("a", {"vision-exe": "/bin/sh"}), ("server", {"host": "0.0.0.0"}), ("server", {"api-key": "sk-123"}),
                                ("server", {"cors-origin": ["*"]}), ("engine", {"trace-dir": "/x"})):
            for who in ({"Authorization": "Bearer k"}, lan):
                for path, extra in (("/api/salty/propose", {}), ("/api/salty/save", {"revision": self.revision()})):
                    code, got = self.post(path, {"target": target, "changes": changes, **extra}, **who)
                    self.assertEqual(code, 400)
                    self.assertIn("by hand", got["error"]["message"])
                    self.assertNotIn("sk-123", json.dumps(got))
        self.assertEqual(self.path.read_text(), CONFIG)

    def test_bad_requests(self):
        self.start()
        for body in ({}, {"target": "engine"}, {**CHANGE, "text": "{}"}, {**CHANGE, "path": "/etc/x"}, {**CHANGE, "revision": "x"},
                     {"target": "engine", "changes": {"engine-bin": "/bin/sh"}}, []):
            with self.subTest(body=body):
                self.assertEqual(self.post("/api/salty/propose", body)[0], 400)
        code, got = self.post("/api/salty/save", {"target": "server", "changes": {"host": "0.0.0.0"}, "revision": self.revision()})
        self.assertEqual(code, 400)
        self.assertIn("host can't be changed", got["error"]["message"])
        self.assertEqual(self.path.read_text(), CONFIG)
        with mock.patch.object(ConfigEditor, "save", side_effect=PermissionError(13, "Permission denied")):
            code, got = self.save()
        self.assertEqual((code, got["error"]["message"]), (500, "the config file can't be written: Permission denied"))
        self.httpd.router.shared.config_editor = None
        self.assertEqual(self.propose()[0], 409)

    def test_no_save_while_the_models_register(self):
        """The start reads the file once more for its engine checks: until those end a save could reach half of them."""
        self.start()
        with mock.patch("serve.router.Router.registering", new_callable=mock.PropertyMock, return_value=True):
            code, got = self.save()
        self.assertEqual((code, self.path.read_text()), (503, CONFIG))
        self.assertIn("still starting", got["error"]["message"])


if __name__ == "__main__":
    unittest.main()
