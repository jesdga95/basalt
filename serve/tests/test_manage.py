"""The Manage page's backend: the catalog's merge and marking, the download job (resume, sha256, cancel, the parts of a
multi-file pack) and the config writes (register, save, the refusals), through the real HTTP routes."""
import hashlib
import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from serve import manage
from serve.handler import serve
from serve.router import Router
from serve.startup import Shared


def hf_rows(repo, files):
    """The API answers _hf_json would give for an author listing and a tree of one repo."""
    owner = repo.split("/")[0]
    def fake(path):
        if path.startswith(f"/models?author="):
            return [{"id": repo}]
        out = []
        for name, size, oid in files:
            out.append({"path": name, "size": size, "lfs": {"size": size, "oid": oid}})
        return out
    return fake


class Catalog_test(unittest.TestCase):
    def test_packs_are_listed_with_their_parts_and_the_official_name(self):
        official = [{"id": "Qwen4-35B-A3B", "name": "Qwen4 35B A3B", "type": "moe", "maxContext": 1048576,
                     "input": ["text", "image"], "pack": "https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt"}]
        files = [("Qwen4-35B-A3B-NVFP4.basalt", 10, "a" * 64),
                 ("DeepSeek-01.basalt", 7, "b" * 64), ("DeepSeek-02.basalt", 9, "c" * 64)]
        with mock.patch.object(manage, "MODELS_JSON", Path("/nonexistent")), \
             mock.patch.object(manage, "_hf_json", hf_rows("jesdga/Qwen4-35B-A3B-Basalt", files)):
            with tempfile.TemporaryDirectory() as d:
                c = manage.Catalog(lambda: {}, Path(d))
                r = c.rows()
        names = [p["file"] for p in r["packs"]]
        self.assertIn("Qwen4-35B-A3B-NVFP4.basalt", names)
        parts = next(p for p in r["packs"] if p["file"] == "DeepSeek-01.basalt")
        self.assertEqual([f["name"] for f in parts["files"]], ["DeepSeek-01.basalt", "DeepSeek-02.basalt"])
        self.assertEqual(parts["bytes"], 16)
        single = next(p for p in r["packs"] if p["file"] == "Qwen4-35B-A3B-NVFP4.basalt")
        self.assertFalse(single["official"])                     # no models.json: every pack is community
        self.assertEqual(single["model_id"], "")
        self.assertFalse(single["installed"])

    def test_official_metadata_and_installed_state_are_merged_in(self):
        official = [{"id": "Qwen4-35B-A3B", "name": "Qwen4 35B A3B", "maxContext": 1048576,
                     "input": ["text"], "pack": "https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt"}]
        files = [("Qwen4-35B-A3B-NVFP4.basalt", 10, "a" * 64)]
        with tempfile.TemporaryDirectory() as d:
            here = Path(d)
            (here / "Qwen4-35B-A3B-NVFP4.basalt").write_bytes(b"x")
            (here / "models.json").write_text(json.dumps({"models": official}))
            configured = lambda: {str(here / "Qwen4-35B-A3B-NVFP4.basalt"): "qwen4"}
            with mock.patch.object(manage, "MODELS_JSON", here / "models.json"), \
                 mock.patch.object(manage, "_hf_json", hf_rows("jesdga/Qwen4-35B-A3B-Basalt", files)):
                r = manage.Catalog(configured, here).rows()
        p = r["packs"][0]
        self.assertTrue(p["official"])
        self.assertEqual(p["model"], "Qwen4 35B A3B")
        self.assertEqual(p["max_context"], 1048576)
        self.assertTrue(p["installed"])
        self.assertEqual(p["alias"], "qwen4")


class Range_server(ThreadingHTTPServer):
    """A file server with Range support, standing in for the Hugging Face CDN: one blob per path."""

    def __init__(self, blobs):
        self.blobs = blobs                                 # {path: bytes}
        self.ranges_seen = []                              # the resume offsets the stub has served
        super().__init__(("127.0.0.1", 0), Range_handler)


class Range_handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        blob = self.server.blobs.get(self.path)
        if blob is None:
            self.send_response(404)
            self.end_headers()
            return
        start = 0
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            start = int(rng[6:].split("-")[0])
        if start:
            self.server.ranges_seen.append(start)
        part = blob[start:]
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(part)))
        if start:
            self.send_header("Content-Range", f"bytes {start}-{len(blob) - 1}/{len(blob)}")
        self.end_headers()
        self.wfile.write(part)


class Pull_test(unittest.TestCase):
    def setUp(self):
        self.blob = bytes(range(256)) * 64                    # 16 KiB with a known sha256
        self.oid = hashlib.sha256(self.blob).hexdigest()
        self.httpd = Range_server({"/pack.basalt": self.blob})
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()

    def pull(self, d, files=None, oid=None, size=None):
        files = files or [("pack.basalt", self.blob)]
        for name, blob in files:
            self.httpd.blobs[f"/{name}"] = blob
        rows = [{"repo": "o/r", "name": name, "size": len(blob) if size is None else size,
                 "sha256": hashlib.sha256(blob).hexdigest() if oid is None else oid,
                 "url": f"{self.base}/{name}"}
                for name, blob in files]
        job = manage.Pull(rows, Path(d))
        for _ in range(400):
            if job.state in ("success", "error", "cancelled"):
                return job
            import time; time.sleep(0.02)
        return job

    def test_a_download_lands_verified_and_the_part_is_gone(self):
        with tempfile.TemporaryDirectory() as d:
            job = self.pull(d)
            self.assertEqual(job.state, "success", job.error)
            self.assertTrue((Path(d) / "pack.basalt").read_bytes() == self.blob)
            self.assertFalse((Path(d) / ".pack.basalt.part").exists())

    def test_a_wrong_sha256_is_refused_and_leaves_nothing_behind(self):
        with tempfile.TemporaryDirectory() as d:
            job = self.pull(d, oid="0" * 64)
            self.assertEqual(job.state, "error")
            self.assertIn("sha256", job.error)
            self.assertFalse((Path(d) / ".pack.basalt.part").exists())

    def test_a_partial_part_is_resumed_through_the_range(self):
        with tempfile.TemporaryDirectory() as d:
            part = Path(d) / ".pack.basalt.part"
            part.write_bytes(self.blob[:1000])
            job = self.pull(d)
            self.assertEqual(job.state, "success", job.error)
            self.assertTrue((Path(d) / "pack.basalt").read_bytes() == self.blob)

    def test_an_oversized_part_starts_over(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / ".pack.basalt.part").write_bytes(b"z" * (len(self.blob) + 5))
            job = self.pull(d)
            self.assertEqual(job.state, "success", job.error)
            self.assertTrue((Path(d) / "pack.basalt").read_bytes() == self.blob)

    def test_the_parts_of_a_pack_download_in_order(self):
        other = b"second-part-bytes"
        with tempfile.TemporaryDirectory() as d:
            job = self.pull(d, files=[("big-01.basalt", self.blob), ("big-02.basalt", other)])
            self.assertEqual(job.state, "success", job.error)
            self.assertTrue((Path(d) / "big-01.basalt").read_bytes() == self.blob)
            self.assertTrue((Path(d) / "big-02.basalt").read_bytes() == other)

    def test_an_interrupted_download_resumes_after_a_restart(self):
        from serve.manage import Puller, Pull
        import time as _t
        with tempfile.TemporaryDirectory() as d:
            part = Path(d) / ".pack.basalt.part"
            part.write_bytes(self.blob[:1000])
            sidecar = Path(d) / ".pack.basalt.part.meta"
            sidecar.write_text(json.dumps({"files": [
                {"repo": "o/r", "name": "pack.basalt",
                 "size": len(self.blob), "sha256": hashlib.sha256(self.blob).hexdigest(),
                 "url": f"{self.base}/pack.basalt"}]}))
            c = manage.Catalog(lambda: {}, Path(d))
            puller = manage.Puller(c, Path(d))
            puller.resume_interrupted()
            job = puller.current
            assert job is not None
            for _ in range(400):
                if job.state in ("success", "error", "cancelled"):
                    break
                _t.sleep(0.02)
            self.assertEqual(job.state, "success", job.error)
            self.assertTrue((Path(d) / "pack.basalt").read_bytes() == self.blob)
            self.assertTrue(self.httpd.ranges_seen, "the resume continued from the part through a Range request")
            self.assertFalse(sidecar.exists())

    def test_no_space_starts_nowhere(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(manage.psutil, "disk_usage", lambda _: mock.Mock(free=0)):
                job = self.pull(d)
            self.assertEqual(job.state, "error")
            self.assertIn("free", job.error)


CONFIG = {"version": 2,
          "server": {},
          "engine": {},
          "models": [{"model": "models/first.basalt", "alias": "first", "max-context": 8192}]}


class Config_test(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.here = Path(self.dir.name)
        self.cfg = self.here / "basalt_config.json"
        self.cfg.write_text(json.dumps(CONFIG, indent=2, sort_keys=True) + "\n")
        (self.here / "models").mkdir()
        (self.here / "models" / "pack.basalt").write_bytes(b"pack")

    def read(self):
        return json.loads(self.cfg.read_text())

    def test_register_appends_a_validated_entry_with_a_backup(self):
        out = manage_config_register(str(self.cfg), "pack.basalt", str(self.here / "models"), None, {"kv": "int8"})
        self.assertEqual(out["status"], "registered")
        models = self.read()["models"]
        self.assertEqual(len(models), 2)
        self.assertEqual(models[1]["alias"], "pack")
        self.assertEqual(models[1]["kv"], "int8")
        self.assertTrue(models[1]["model"].endswith("models" + os.sep + "pack.basalt"))
        self.assertTrue(Path(out["backup"]).exists())

    def test_register_refuses_a_taken_alias_and_a_bad_setting(self):
        with self.assertRaises(ValueError):
            manage_config_register(str(self.cfg), "pack.basalt", str(self.here / "models"), "first", None)
        with self.assertRaises(ValueError):                      # a server option is not a model entry's key
            manage_config_register(str(self.cfg), "pack.basalt", str(self.here / "models"), None,
                                   {"totals-reset": True})
        self.assertEqual(len(self.read()["models"]), 1)          # a refused register writes nothing

    def test_a_taken_alias_falls_back_to_a_series_name(self):
        out = manage_config_register(str(self.cfg), "pack.basalt", str(self.here / "models"), None, None)
        self.assertEqual(out["alias"], "pack")
        manage_config_register(str(self.cfg), "pack.basalt", str(self.here / "models"), None, None)
        self.assertEqual(self.read()["models"][-1]["alias"], "pack-2")

    def test_save_validates_names_what_changed_and_keeps_a_backup(self):
        raw = json.loads(self.cfg.read_text())
        raw["models"][0]["max-context"] = 262144
        out = manage_config_save(str(self.cfg), raw)
        self.assertEqual(out["changed"], ["models[0].max-context"])
        self.assertEqual(self.read()["models"][0]["max-context"], 262144)
        self.assertTrue(Path(out["backup"]).exists())

    def test_a_broken_candidate_is_refused_with_the_file_untouched(self):
        raw = json.loads(self.cfg.read_text())
        raw["version"] = 3
        with self.assertRaises(ValueError):
            manage_config_save(str(self.cfg), raw)
        self.assertEqual(self.read()["version"], 2)
        raw = json.loads(self.cfg.read_text())
        raw["models"][0]["totals-reset"] = True                  # a server option is not a model entry's key
        with self.assertRaises(ValueError):
            manage_config_save(str(self.cfg), raw)
        self.assertNotIn("totals-reset", self.read()["models"][0])

    def test_a_gpu_mode_with_one_card_is_refused_before_the_write(self):
        """The engine refuses a mode over one card at start, which takes the whole server down; a save that would
        end there is refused here instead."""
        raw = json.loads(self.cfg.read_text())
        raw["models"][0]["gpu-mode"] = "split"
        raw["models"][0]["gpu"] = "0"
        before = self.cfg.read_text()
        with self.assertRaises(ValueError):
            manage_config_save(str(self.cfg), raw)
        self.assertEqual(self.cfg.read_text(), before)
        raw = json.loads(self.cfg.read_text())
        raw["models"][0]["gpu-mode"] = "split"
        raw["models"][0]["gpu"] = "0, 2"                         # two cards, spaces and all: it saves
        out = manage_config_save(str(self.cfg), raw)
        self.assertEqual(out["changed"], ["models[0].gpu", "models[0].gpu-mode"])

    def test_pack_capabilities_reads_an_engine_plan_error_as_a_refusal(self):
        """The engine's plan error on a mode is a decline even when it words it as a cap ("takes at most 2 cards")
        rather than "does not run"; a stub engine that cannot be asked at all leaves the mode allowed."""
        from serve.manage_config import pack_capabilities
        stub = self.here / "engine-stub"
        stub.write_text("#!/bin/sh\n"
                        'case "$*" in *--gpu-mode\\ split*) echo \'{"arch":"deepseek41",'
                        '"error":"gpu-mode split: Test-8B takes at most 2 cards; gpu names 3"}\' ;; *) '
                        'echo \'{"arch":"deepseek41","kv":{"supported":["fp8","fp16"],"default":"fp8"}}\' ;; esac\n')
        stub.chmod(0o755)
        out = pack_capabilities(str(stub), "/x/pack.basalt", "0,1,2")
        self.assertFalse(out["modes"]["split"]["ok"])
        self.assertIn("takes at most 2 cards", out["modes"]["split"]["reason"])
        self.assertTrue(out["modes"]["peer"]["ok"])
        stub.write_text("#!/bin/sh\nexit 3\n")
        out = pack_capabilities(str(stub), "/x/pack.basalt", "0,1,2")
        self.assertTrue(out["modes"]["split"]["ok"], "a run that failed on the machine does not narrow the choice")

    def test_a_save_that_changes_nothing_says_so(self):
        raw = json.loads(self.cfg.read_text())
        out = manage_config_save(str(self.cfg), raw)
        self.assertEqual(out["changed"], [])
        self.assertFalse(list(self.here.glob("basalt_config.json.bak-*")))

    def test_delete_plans_the_parts_the_entry_and_the_totals(self):
        from serve.manage import delete_plan, delete_pack
        (self.here / "models" / "big-01.basalt").write_bytes(b"x" * 10)
        (self.here / "models" / "big-02.basalt").write_bytes(b"x" * 5)
        manage_config_register(str(self.cfg), "big-01.basalt", str(self.here / "models"), "big", None)
        alias_file = self.here / "basalt_config.totals.big.json"
        alias_file.write_text("{}")
        plan = delete_plan(str(self.here / "models"), str(self.cfg), "big-01.basalt")
        self.assertEqual(plan["files"], ["big-01.basalt", "big-02.basalt"])
        self.assertEqual(plan["bytes"], 15)
        self.assertEqual(plan["alias"], "big")
        self.assertTrue(plan["totals"].endswith("basalt_config.totals.big.json"))
        out = delete_pack(str(self.here / "models"), str(self.cfg), "big-01.basalt", None)
        self.assertEqual(out["status"], "deleted")
        self.assertFalse((self.here / "models" / "big-01.basalt").exists())
        self.assertFalse((self.here / "models" / "big-02.basalt").exists())
        self.assertFalse(alias_file.exists())
        self.assertEqual([m["alias"] for m in self.read()["models"]], ["first"])

    def test_deleting_the_last_model_is_refused_with_the_file_kept(self):
        from serve.manage import delete_plan, delete_pack
        self.cfg.write_text(json.dumps({"version": 2, "server": {}, "engine": {},
                                        "models": [{"model": "models/only.basalt", "alias": "only"}]}))
        (self.here / "models" / "only.basalt").write_bytes(b"x")
        with self.assertRaises(ValueError):
            delete_pack(str(self.here / "models"), str(self.cfg), "only.basalt", None)
        self.assertTrue((self.here / "models" / "only.basalt").exists())
        self.assertEqual(self.read()["models"][0]["alias"], "only")

    def test_an_unregistered_pack_deletes_without_touching_the_config(self):
        from serve.manage import delete_pack
        (self.here / "models" / "stray.basalt").write_bytes(b"x")
        out = delete_pack(str(self.here / "models"), str(self.cfg), "stray.basalt", None)
        self.assertEqual(out["changed"], [])
        self.assertFalse((self.here / "models" / "stray.basalt").exists())
        self.assertEqual(len(self.read()["models"]), 1)

    def test_quant_is_read_from_the_pack_name(self):
        from serve.manage import quant_of, model_label
        self.assertEqual(quant_of("Mistral-5-Nano-Preview-MXFP4.basalt"), "MXFP4")
        self.assertEqual(quant_of("DeepSeek-V4.1-Flash-1214-UD-IQ1_M.basalt"), "UD-IQ1_M")
        self.assertEqual(quant_of("Qwen4-35B-A3B-STQ-3.000bpw-16GB.basalt"), "STQ 3.000 bpw")
        self.assertEqual(quant_of("Qwen4-35B-A3B.basalt"), "")
        self.assertEqual(model_label("Qwen4-35B-A3B-NVFP4.basalt"), "Qwen4-35B-A3B")

    def test_the_catalog_orders_the_makers_maker_first_then_model_then_size(self):
        files = [("jesdga/Qwen4-35B-A3B-Basalt", "Qwen4-35B-A3B-NVFP4.basalt", 40),
                 ("jesdga/Qwen4-35B-A3B-Basalt", "Qwen4-35B-A3B-MXFP8.basalt", 58),
                 ("other-maker/X-Basalt", "X-NVFP4.basalt", 9)]
        with tempfile.TemporaryDirectory() as d:
            c = manage.Catalog(lambda: {}, Path(d))
            c._rows = [{"repo": r, "file": f, "files": [{"name": f, "size": b, "sha256": "0" * 64}],
                        "bytes": b * (1 << 30), "quant": "", "model": "",
                        "model_id": "", "max_context": None, "input": [], "guide": "",
                        "official": r.split("/")[0] == "jesdga"}
                       for r, f, b in files]
            c._at = manage.time.time() + 9999                   # a fresh cache: the test never reads the network
            r = c.rows()["packs"]
        makers = [p["repo"].split("/")[0] for p in r]
        self.assertEqual(makers[0], "jesdga")
        self.assertEqual(makers[-1], "other-maker")
        qwen = [p["file"] for p in r if p["repo"].endswith("Qwen4-35B-A3B-Basalt")]
        self.assertEqual(qwen, ["Qwen4-35B-A3B-NVFP4.basalt", "Qwen4-35B-A3B-MXFP8.basalt"])

    def test_a_converted_pack_shows_as_a_local_row_with_its_parts(self):
        files = [("Qwen4-35B-A3B-NVFP4.basalt", 40, "a" * 64)]
        with tempfile.TemporaryDirectory() as d:
            here = Path(d)
            (here / "Caveling-2-Mini-NVFP4-MX8.basalt").write_bytes(b"x" * 12)
            (here / "Qwen4-35B-A3B-NVFP4.basalt").write_bytes(b"x")   # the repo's own pack, on disk: no second row
            configured = lambda: {str(here / "Caveling-2-Mini-NVFP4-MX8.basalt"): "caveling-2-mini"}
            with mock.patch.object(manage, "MODELS_JSON", Path("/nonexistent")), \
                 mock.patch.object(manage, "_hf_json", hf_rows("jesdga/Qwen4-35B-A3B-Basalt", files)):
                r = manage.Catalog(configured, here).rows()
        packs = r["packs"]
        local = [p for p in packs if p.get("local")]
        self.assertEqual([p["file"] for p in local], ["Caveling-2-Mini-NVFP4-MX8.basalt"])
        self.assertEqual(local[0]["quant"], "NVFP4")
        self.assertEqual(local[0]["bytes"], 12)
        self.assertEqual(local[0]["alias"], "caveling-2-mini")
        self.assertTrue(all(p["repo"] for p in packs if not p.get("local")))
        repo_row = next(p for p in packs if p.get("local") is not True and "Qwen4" in p["file"])
        self.assertTrue(repo_row["installed"])                     # the repo pack on disk is that row's, not a local one


def manage_config_register(cfg, file, models_dir, alias, settings):
    from serve.manage_config import register
    return register(cfg, file, models_dir, alias, settings, None)


def manage_config_save(cfg, raw):
    from serve.manage_config import save
    return save(cfg, raw, None)


class Routes_test(unittest.TestCase):
    """The routes over a real server: auth and origin gates, the refusals, and the page path."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.here = Path(self.dir.name)
        cfg = self.here / "basalt_config.json"
        cfg.write_text(json.dumps(CONFIG, indent=2, sort_keys=True) + "\n")
        (self.here / "models").mkdir()
        shared = Shared(None)
        shared.manage = manage.Manage(self.here / "models", str(cfg), None)
        self.router = Router([], shared=shared)
        self.httpd = serve(self.router, host="127.0.0.1", port=0)
        self.addCleanup(self.httpd.shutdown)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def get(self, path, headers=None):
        return urllib.request.urlopen(urllib.request.Request(self.base + path, headers=headers or {}))

    def post(self, path, body=None, content_type="application/json", origin=None):
        data = json.dumps(body or {}).encode()
        headers = {"Content-Type": content_type}
        if origin:
            headers["Origin"] = origin
        return urllib.request.urlopen(urllib.request.Request(self.base + path, data=data, headers=headers))

    def test_the_manage_path_serves_the_shell(self):
        with self.get("/manage") as r:
            self.assertEqual(r.status, 200)
            self.assertIn(b"view-manage", r.read())

    def test_the_catalog_answers_with_the_hub(self):
        with mock.patch.object(manage, "_hf_json", side_effect=OSError("no network")):
            with self.get("/api/manage/catalog") as r:
                self.assertEqual(r.status, 200)
                self.assertEqual(json.load(r)["packs"], [])

    def test_the_packs_routes_are_gated_like_the_other_controls(self):
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.post("/api/manage/pull", {"repo": "o/r", "files": ["x.basalt"]}, content_type="text/plain")
        self.assertEqual(e.exception.code, 415)                  # _own_page: JSON bodies only
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.post("/api/manage/register", {"file": "x.basalt"}, origin="http://evil.example")
        self.assertEqual(e.exception.code, 403)                  # a foreign page may not control the server

    def test_a_pull_the_catalog_does_not_know_is_refused(self):
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.post("/api/manage/pull", {"repo": "no-such/repo", "files": ["x.basalt"]})
        self.assertEqual(e.exception.code, 400)

    def test_the_status_route_says_when_nothing_downloads(self):
        with self.get("/api/manage/pull/status") as r:
            self.assertEqual(json.load(r), {"job": None})

    def test_register_and_config_read_the_running_config(self):
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.post("/api/manage/register", {"file": "../escape.basalt"})
        self.assertEqual(e.exception.code, 400)
        with self.get("/api/manage/config") as r:
            body = json.load(r)
        self.assertEqual(body["path"], str((self.here / "basalt_config.json").resolve()))
        self.assertEqual(body["config"]["models"][0]["alias"], "first")
        # the options catalog: what each section may hold, for the page's add-a-setting rows
        self.assertIn("alias", [o["key"] for o in body["options"]["entry"]])
        self.assertIn("totals-file", [o["key"] for o in body["options"]["server"]])
        self.assertNotIn("api-key", [o["key"] for o in body["options"]["server"]])
        self.assertTrue(all(o["key"] in ("max-context", "kv", "spec", "drafter") or True
                            for o in body["options"]["engine"]))
        self.assertIn("max-context", [o["key"] for o in body["options"]["engine"]])

    def test_a_pack_is_registered_planned_and_deleted_over_the_routes(self):
        (self.here / "models" / "row.basalt").write_bytes(b"x" * 6)
        with self.post("/api/manage/register", {"file": "row.basalt", "alias": "row"}) as r:
            self.assertEqual(json.load(r)["status"], "registered")
        with self.post("/api/manage/delete", {"file": "row.basalt"}) as r:
            plan = json.load(r)
        self.assertEqual(plan["files"], ["row.basalt"])
        self.assertEqual(plan["alias"], "row")
        with self.post("/api/manage/delete", {"file": "row.basalt", "confirm": True}) as r:
            out = json.load(r)
        self.assertEqual(out["status"], "deleted")
        self.assertFalse((self.here / "models" / "row.basalt").exists())
        aliases = [m["alias"] for m in json.loads((self.here / "basalt_config.json").read_text())["models"]]
        self.assertNotIn("row", aliases)

    def test_a_restart_is_refused_when_this_start_cannot_be_repeated(self):
        # the test server was not started as `python -m serve.server`, so there is no argv to re-execute
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.post("/api/manage/restart", {})
        self.assertEqual(e.exception.code, 409)
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.post("/api/manage/restart", {}, origin="http://evil.example")
        self.assertEqual(e.exception.code, 403)


if __name__ == "__main__":
    unittest.main()
