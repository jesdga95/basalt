"""Cluster identity, aging, bounded histories and model-independent hardware accounting."""
import json
import unittest

from serve.engine.cluster_metrics import ClusterMetrics
from serve.prometheus import PromStats, render_prometheus
from serve.tests.test_console_page import HARNESS, NODE, ROOT
from pathlib import Path
import subprocess
import tempfile
import sys
from serve.engine.process import ProcessEngine
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.service import Service
from serve.util.text import ByteTokenizer
from types import SimpleNamespace
from unittest import mock
from serve.engine import lifeline


def cluster(epoch="one", sequence=1):
    return {"schema": 1, "epoch": epoch, "coordinator_host": 0, "nodes": [
        {"host": h, "state": "ready", "age_ms": 0, "cpu_rows": 10, "gpu_rows": 20, "batches": 2,
         "rpc_us": 4000, "tx_bytes": 100, "rx_bytes": 200,
         "round_trip_us": 6000, "prepare_us": 500, "submit_us": 500, "drain_us": 2000,
         "failures": 0, "cancellations": 0, "ready": True, "in_flight": False, "queued": 0,
         "pools": [{"gpu": -1, "experts": 2, "bytes": 4096, "reserved": 1024}],
         "hardware": {"sequence": sequence, "threads": 8 if h == 0 else 16, "cpu": 50 if h == 0 else 20,
                      "ram_total": 65536, "ram_available": 32768, "gpus": [
                          {"index": i, "name": "GPU <test>", "uuid": f"GPU-{h}-{i}", "util": 80,
                           "mem_used": 8192, "mem_total": 16384, "temp": 60, "power": 100,
                           "power_limit": 180, "sm_clock": 2400, "mem_clock": 15000} for i in (0, 1)]}}
        for h in (0, 1)]}


class ClusterTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.collector = ClusterMetrics(clock=lambda: self.now)

    def feed(self, data):
        return self.collector.feed("XCLUSTER " + json.dumps(data))

    def test_two_hosts_and_coordinator_overlap(self):
        self.assertTrue(self.feed(cluster()))
        s = self.collector.snapshot()
        self.assertEqual(s["summary"]["total_gpus"], 4)
        self.assertEqual(s["summary"]["power_w"], 400)
        self.assertEqual(s["summary"]["cpu"], 30)
        self.assertEqual([(n["host"], g["index"]) for n in s["nodes"] for g in n["hardware"]["gpus"]],
                         [(0, 0), (0, 1), (1, 0), (1, 1)])

    def test_stale_sample_cannot_be_freshened_by_repeated_publication(self):
        self.feed(cluster())
        self.now += 5
        self.feed(cluster())
        s = self.collector.snapshot()
        self.assertEqual(s["nodes"][0]["health"], "stale")
        self.assertIsNone(s["nodes"][0]["hardware"]["gpus"][0]["util"])
        self.assertTrue(s["summary"]["partial"])
        self.assertIsNone(s["summary"]["power_w"])
        self.assertEqual(s["summary"]["vram_total"], 65536)

    def test_offline_topology_and_restart(self):
        self.feed(cluster())
        s = self.collector.snapshot(online=False)
        self.assertEqual(s["nodes"][1]["health"], "offline")
        self.assertEqual(s["nodes"][1]["hardware"]["gpus"][0]["uuid"], "GPU-1-0")
        self.collector.begin()
        self.assertEqual(self.collector.snapshot()["nodes"][0]["health"], "offline")
        self.feed(cluster("new engine", 1))
        self.assertEqual(self.collector.snapshot()["nodes"][0]["health"], "fresh")

    def test_partial_gpu_and_unknown_nvml(self):
        data = cluster()
        data["nodes"][1]["state"] = "failed"
        self.feed(data)
        s = self.collector.snapshot()
        self.assertEqual(s["summary"]["power_w"], 200)
        self.assertEqual(s["summary"]["fresh_gpus"], 2)
        self.assertTrue(s["summary"]["partial"])
        data["nodes"][1]["hardware"]["gpus"] = []
        self.assertTrue(self.feed(data))

    def test_restart_before_first_sample_retains_known_inventory(self):
        self.feed(cluster())
        data = cluster("reboot")
        for n in data["nodes"]:
            n["hardware"] = None
            n["state"] = "loading"
            n["ready"] = False
        self.assertTrue(self.feed(data))
        s = self.collector.snapshot()
        self.assertEqual(s["summary"]["total_gpus"], 4)
        self.assertEqual(s["summary"]["fresh_gpus"], 0)
        self.assertTrue(s["summary"]["partial"])
        self.assertEqual(s["nodes"][0]["hardware"]["gpus"][0]["uuid"], "GPU-0-0")

    def test_histories_are_bounded_and_multiple_viewers_do_not_resample(self):
        for seq in range(1, 91):
            self.now += 1
            self.feed(cluster(sequence=seq))
            self.collector.snapshot()
        before = self.collector.snapshot()
        for _ in range(20):
            self.assertEqual(self.collector.snapshot(), before)
        self.assertEqual(len(before["nodes"][0]["history"]["gpus"][0]["util"]), 60)

    def test_invalid_snapshots_do_not_replace_cache(self):
        self.feed(cluster(sequence=2))
        before = self.collector.snapshot()
        bad = []
        for mutation in (lambda d: d["nodes"].append(d["nodes"][0]),
                         lambda d: d["nodes"][0]["hardware"]["gpus"].append(d["nodes"][0]["hardware"]["gpus"][0]),
                         lambda d: d["nodes"][0].pop("hardware"),
                         lambda d: d["nodes"][1]["hardware"].update(sequence=1),
                         lambda d: d["nodes"][0]["hardware"].update(cpu=float("nan"))):
            data = cluster(sequence=2)
            mutation(data)
            bad.append(data)
        for data in bad:
            self.assertFalse(self.feed(data))
            self.assertEqual(self.collector.snapshot(), before)
        self.assertFalse(self.collector.feed("XCLUSTER {}"))
        self.assertFalse(self.collector.feed("XCLUSTER " + " " * (4 << 20)))

    def test_prometheus_has_unique_bounded_host_gpu_labels(self):
        self.feed(cluster())
        text = render_prometheus([({"engine": {"model": "model"}, "cluster": self.collector.snapshot()}, PromStats().snapshot())])
        rows = [l for l in text.splitlines() if l.startswith("basalt_cluster_gpu_power_watts{")]
        self.assertEqual(len(rows), 4)
        self.assertTrue(any('host="1",gpu="0"' in r for r in rows))
        self.assertNotIn("GPU-1-0", text)

    def test_service_metrics_uses_cluster_and_preserves_model_token_accounting(self):
        tok = ByteTokenizer()
        engine = MockEngine(tok, "Hi.")
        engine.cluster = self.collector
        engine.proc = SimpleNamespace(poll=lambda: None)
        self.feed(cluster())
        svc = Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        m = svc.metrics()
        self.assertEqual(m["cluster"]["summary"]["total_gpus"], 4)
        self.assertEqual(m["totals"]["written"], 0)
        engine.proc = None
        self.assertEqual(svc.metrics()["cluster"]["nodes"][0]["health"], "offline")

    def test_process_consumes_metrics_before_ready_and_retains_after_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "engine.py"
            snapshot = "XCLUSTER " + json.dumps(cluster())
            path.write_text("import sys\nprint(" + repr(snapshot) + ", flush=True)\n"
                            "print('READY 64 stop', flush=True)\n"
                            "for line in sys.stdin:\n"
                            " if line.startswith('QUIT'): break\n")
            popen = lifeline.popen
            with mock.patch.object(lifeline, "popen", lambda argv, **kw: popen([argv[0], *argv[2:]], **kw)):
                engine = ProcessEngine(sys.executable, [str(path)])
            try:
                self.assertEqual(engine.cluster.snapshot()["summary"]["total_gpus"], 4)
                self.assertTrue(engine.lines.empty(), "telemetry must not enter request replies")
            finally:
                engine.close()
            self.assertEqual(engine.cluster.snapshot(online=False)["nodes"][0]["health"], "offline")

    @unittest.skipUnless(NODE, "needs node")
    def test_web_cluster_groups_escape_names_and_keep_svg_ids_unique(self):
        self.feed(cluster())
        source = HARNESS[:HARNESS.index('const input = JSON.parse')] + r'''
const input = JSON.parse(fs.readFileSync(0, "utf8"));
const app = process.argv[2];
vm.runInNewContext(fs.readFileSync(app.replace(/app\.js$/, "topbar.js"), "utf8") + "\n"
  + fs.readFileSync(app.replace(/app\.js$/, "lock.js"), "utf8") + "\n" + unwrapApp(app) + `
  globalThis.out = clusterHtml(input, {});`, Object.assign(ctx, { input }));
process.stdout.write(ctx.out);
'''
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "render.cjs"
            script.write_text(source)
            r = subprocess.run([NODE, str(script), str(ROOT / "serve/web/app.js")],
                               input=json.dumps(self.collector.snapshot()), capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.count('<section class="cluster-node fresh">'), 2)
        self.assertIn("Coordinator + worker", r.stdout)
        self.assertIn("GPU &lt;test&gt;", r.stdout)
        self.assertNotIn("GPU <test>", r.stdout)
        self.assertIn("2,400", r.stdout)
        self.assertIn("15,000", r.stdout)
        import re
        ids = re.findall(r'id="(sbg\d+)"', r.stdout)
        self.assertEqual(len(ids), len(set(ids)))


if __name__ == "__main__":
    unittest.main()
