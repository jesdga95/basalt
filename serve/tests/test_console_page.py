"""The page contract: what the console's app.js reads of /metrics is what the server sends."""
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.service import Service
from serve.util.loglevel import ERR, WARN
from serve.util.telemetry import GPU_KEYS, Telemetry
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "serve" / "chat_template.jinja"
APP_JS = "\n".join((ROOT / "serve" / "web" / f).read_text(encoding="utf-8") for f in ("console-kit.js", "console-panes.js", "app.js"))
APP_CSS = (ROOT / "serve" / "web" / "app.css").read_text(encoding="utf-8")

# The console's three files are wrapped IIFEs; unwrap lifts the view's code to the top level, as the page contract reads it.
# CRLF checkouts (Windows) keep a \r before every \n, which the \n-anchored wrapper lines would not strip, so unwrap normalizes first.
UNWRAP_JS = r"""const unwrap = src => src.replace(/\r\n/g, "\n").replace(/^(?:\(globalThis\.BTViews|const BTConsole\w+ = )[^\n]*\n/m, "").replace(/\nreturn \{[^\n]*\n\}\)\(\);\s*$/, "\n").replace(/^const \{[^\n]*\} = BTConsole\w+;\n/gm, "");   // the view's code at the top level, as the page contract reads it
const unwrapApp = app => ["console-kit.js", "console-panes.js", "app.js"].map(f => unwrap(fs.readFileSync(app.replace(/app\.js$/, f), "utf8"))).join("\n");   // the three files, as one scope
"""


class PageContract(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.engine = MockEngine(tok, "Hi.")
        self.engine.conversation = {"parked": 2, "bytes": 5, "retained": 1, "evictions": 1, "dropped": 0, "refused": 3,
                                    "restored": 9, "restored_ms": 1.5,
                                    "cache_mib": 6144, "cache_slots": 4, "disk_mib": 131072,
                                    "disk_files": 0, "disk_bytes": 0, "disk_counted": 0, "disk_budget": 0, "disk_read_bytes": 0,
                                    "disk_written_bytes": 0, "disk_streamed_bytes": 0, "disk_evicted": 0,
                                    "disk_dropped": 0, "disk_refused_budget": 0, "disk_refused_queue": 0,
                                    "disk_refused_volume": 0}
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(TEMPLATE))
        self.m = self.svc.metrics()

    def reads(self, var, text=APP_JS):
        return set(re.findall(rf"\b{var}\.([a-z_]+)", text))

    def test_the_top_level_fields(self):
        top = self.reads("M") - {"slots", "models", "swap", "startup", "loaded_requests", "replicas"}   # /slots, and the router's
        self.assertTrue({"live", "engine", "history", "requests", "best", "hardware", "totals", "conversation"} <= top)
        self.assertEqual(top - set(self.m), set())

    def test_the_live_fields(self):
        live = self.reads("live") - {"models"}                         # the router's, with several models loaded
        self.assertTrue({"state", "slots"} <= live)
        self.assertEqual(live - set(self.m["live"]), set())

    def test_the_conversation_and_totals_fields(self):
        self.assertEqual(self.reads("conv") - set(self.m["conversation"]), set())
        totals = APP_JS.split("function drawTotals")[1].split("\n}\n")[0]
        self.assertEqual(self.reads("n", totals) - set(self.m["totals"]), set())
        self.assertEqual(self.reads("t", totals) - set(self.m["totals"]), set())


class PendingFields(unittest.TestCase):
    """Fields the page draws once the server sends them: read only through ahead(), listed in PENDING, and not sent yet."""

    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "Hi."), tok, ChatTemplate.from_file(TEMPLATE))

    def hardware(self):
        """The fields of /metrics' `hardware`: the telemetry's reading."""
        tel = Telemetry(gpu_factory=lambda i: type("NoCard", (), {"ok": lambda self: False})())
        self.addCleanup(tel.stop)
        return set(tel.now) | set(tel.sample())

    def test_every_pending_field_is_listed_and_not_sent_yet(self):
        block = APP_JS.split("const PENDING = {")[1].split("\n};\n")[0]
        listed = {scope: set(re.findall(r'"(\w+)"', names)) for scope, names in re.findall(r"(\w+): \[([^\]]*)\]", block)}
        read = set(re.findall(r'ahead\(\w+, "(\w+)"\)', APP_JS))
        self.assertEqual(read, set().union(*listed.values()))             # each read is listed, each listed field is read
        m = self.svc.metrics()
        sent = {"metrics": set(m), "engine": set(m["engine"]), "slot": set(self.svc.slot_table()[0][0]),
                "gpu": set(GPU_KEYS), "hardware": self.hardware()}
        self.assertLessEqual(set(listed), set(sent))
        for scope, names in listed.items():
            # a field the server now sends is read directly and leaves PENDING
            self.assertEqual(names & sent[scope], set(), scope)


NODE = shutil.which("node")
# app.js run in node over a stub DOM, returning what its pane builders draw for the inputs on stdin
HARNESS = r"""
const fs = require("fs"), vm = require("vm"), { TextDecoder } = require("util");
""" + UNWRAP_JS + r"""const el = () => new Proxy(function () {}, {
  get: (t, k) => k === "classList" ? { toggle() {}, add() {}, remove() {} } : ["style", "dataset"].includes(k) ? {}
    : k === "querySelectorAll" ? () => [] : k === "querySelector" ? () => null : typeof k === "symbol" ? undefined : el(),
  set: () => true, apply: () => el() });
const ctx = { document: { querySelector: () => el(), addEventListener() {}, createElement: () => el(), hidden: false },
  sessionStorage: { getItem: () => null, setItem() {} }, location: { hash: "", host: "" }, fetch: () => new Promise(() => {}),
  ResizeObserver: class { observe() {} }, matchMedia: () => ({ matches: false }), requestAnimationFrame() {}, setTimeout() {},
  clearTimeout() {}, performance: { now: () => 0 }, devicePixelRatio: 1, window: { addEventListener() {} }, console,
  AbortController: class { constructor() { this.signal = { aborted: false }; } abort() { this.signal.aborted = true; } }, TextDecoder };
// app.js resolves UI strings through BTI18N; give the vm the English dictionary, as test_web_logs.cjs does
const enCtx = { window: {} };
vm.runInNewContext(fs.readFileSync(process.argv.slice(2).find(p => p.endsWith("app.js")).replace(/app\.js$/, "i18n-en.js"), "utf8"), enCtx);
const en = enCtx.window.BASALT_LOCALES.en;
ctx.BTI18N = {
  t: (key, params) => {
    let s = en.strings[key] || key;
    if (params) s = s.replace(/\{(\w+)\}/g, (m, k) => params[k] != null ? params[k] : m);
    return s;
  },
  stateLabel: s => en.states[s] || ((s || "idle").charAt(0).toUpperCase() + (s || "idle").slice(1)),
  num: (v, d) => v.toLocaleString("en-US", { minimumFractionDigits: d || 0, maximumFractionDigits: d || 0 }),
  date: (ts, opts) => new Date(ts).toLocaleDateString("en-US", opts),
  tag: "en-US", lang: "en", onChange() {}, apply() {},
};
const input = JSON.parse(fs.readFileSync(0, "utf8"));
vm.runInNewContext(fs.readFileSync(process.argv.slice(2).find(p => p.endsWith("app.js")).replace(/app\.js$/, "topbar.js"), "utf8") + "\n" + fs.readFileSync(process.argv.slice(2).find(p => p.endsWith("app.js")).replace(/app\.js$/, "lock.js"), "utf8") + "\n" + unwrapApp(process.argv[2]) + `
  globalThis.out = {
    slot: Object.values(slotSections(input.slot, [], input.reqs, "full")).join(""),
    card: slotCard(input.slot, [], input.reqs, 100, "full", { draft: true, hit: true, cols: "1fr" }),
    gpu: gpuDetail(input.gpu),
    cache: input.conv ? cacheList(input.conv, { state: "generation" }) : "",
    split: splitCells([["VRAM", "", 0.9, "t0"], ["CPU", "", 0.1, "t2"]], 10),
    empty: splitCells([["VRAM", "", null, "t0"], ["CPU", "", null, "t2"]], 4),
    down: slotsDown(2),
    idle: Object.values(slotSections({ id: 0, n_ctx: 262144, is_processing: false, state: "idle", api: null, tok_s: 0, generated: 0,
      prompt_tokens: 0, reused: null, ttft_s: null, draft_len: null, ctx_used: 18173, drafts_offered: 154, drafts_accepted: 108 }, [],
      [{ id: "r_0007", slot: 0, prompt_tokens: 18005, reused: 18000, output_tokens: 169, decode_tok_s: 209.7, duration_s: 0.9,
         prompt_ms: 30, ttft_s: 0.04, draft_len: 2.5 }], "quarter")).join(""),
    table: input.table ? requestsPane(input.table.live, input.table.reqs, false) : "",
    lone: mine([{ id: "a", slot: null }, { id: "b", slot: 1 }], { id: 0 }).map(r => r.id),
    reads: [{ id: "c", prompt_tokens: 25797, reused: 25761, prompt_ms: 31 }, { id: "d", prompt_tokens: 24950, reused: 0, prompt_ms: 2166 }],
  };
  out.headline = out.reads.find(realRead).id;
  out.best = bestRead({}, out.reads).id;
  out.serverBest = bestRead({ prefill: { id: "s", tok_s: 1 } }, out.reads).id;`, Object.assign(ctx, { input }));
process.stdout.write(JSON.stringify(ctx.out));
"""


@unittest.skipUnless(NODE, "needs node")
class MissingFieldsHide(unittest.TestCase):
    """What the server does not send yet is left out of the panels, and drawn once it arrives."""

    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "Hi."), tok, ChatTemplate.from_file(TEMPLATE))
        self.slot = {**self.svc.slot_table()[0][0], "is_processing": True, "state": "generation", "generated": 10}
        self.gpu = {k: None for k in GPU_KEYS} | {"index": 0, "mem_used": 1, "mem_total": 2, "pcie_gen": 5, "pcie_width": 16}

    def draw(self, slot, gpu, conv=None):
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as f:
            f.write(HARNESS)
        self.addCleanup(os.unlink, f.name)
        r = subprocess.run([NODE, f.name, str(ROOT / "serve" / "web" / "app.js")],
                           input=json.dumps({"slot": slot, "gpu": gpu, "reqs": [], "conv": conv}),
                           capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(r.stdout)

    def test_the_fields_the_server_sends_draw_and_the_rest_are_left_out(self):
        out = self.draw(self.slot, self.gpu)
        self.assertIn("Current request", out["slot"])
        self.assertIn("Context", out["slot"])
        for gone in ("Expert lookups", "Elapsed", "Endpoint", "Read time", "Drafting", 'class="pos"'):
            self.assertNotIn(gone, out["slot"])                         # no per-slot split, start, path, read time or drafts
        self.assertIn("PCIe link", out["gpu"])
        self.assertIn("Traffic in", out["gpu"])
        for gone in ("SM clock", "Memory clock", "Host → GPU", "Experts held", "Throttling"):
            self.assertNotIn(gone, out["gpu"])

    def test_each_lights_up_when_its_field_arrives(self):
        slot = {**self.slot, "started": 1, "path": "/v1/messages", "prompt_ms": 310.0, "accept_pos": [0.9, 0.5],
                "drafts_offered": 40, "drafts_accepted": 30, "draft_len": 2.0,
                "hit": {"vram": 0.9, "peer": None, "cpu": 0.1, "lookups_s": 1, "peer_s": 0, "ram_s": 1}}
        out = self.draw(slot, {**self.gpu, "sm_clock": 2680, "throttle": "", "expert_slots": 9})
        for shown in ("Expert lookups", "Elapsed", "Read time", "Drafting", 'class="pos"'):
            self.assertIn(shown, out["slot"])
        self.assertIn("messages", out["card"].split("</header>")[0])          # the endpoint, in the card's header
        # the panel never scrolls: at most four rows under each section's figure
        for sec in out["card"].split("<section>")[1:]:
            self.assertLessEqual(sec.count("<dt>"), 4)
        for shown in ("SM clock", "Experts held", "Throttling"):
            self.assertIn(shown, out["gpu"])

    def test_the_disk_row_shows_the_figure_the_budget_governs(self):
        """The tier's cap is enforced against `disk_counted`; `disk_bytes` carries queued writes too, so printing it
        reads as a tier near its cap while one park is still in the writer's queue."""
        conv = {"cache_mib": 6144, "cache_slots": 4, "disk_mib": 131072, "parked": 2, "bytes": 5,
                "disk_files": 12, "disk_bytes": 136639386976, "disk_counted": 135250067456, "disk_budget": 137438953472}
        row = self.draw(self.slot, self.gpu, conv)["cache"]
        self.assertIn("126.0 GiB / 128.0 GiB", row)          # what the trim compares against the cap
        self.assertNotIn("127.3 GiB", row)                   # not the figure with a queued park inside it
        old = {k: v for k, v in conv.items() if k != "disk_counted"}
        self.assertIn("127.3 GiB / 128.0 GiB", self.draw(self.slot, self.gpu, old)["cache"])   # an older engine

    def test_the_ram_tier_says_what_its_occupied_gib_is(self):
        """`bytes` is what the tier's budget is charged, and the retained K/V of a live session is part of it without
        being a parked conversation: an emptied tier must not read as 0 chats holding 0.3 GiB."""
        conv = {"cache_mib": 12288, "cache_slots": 4, "disk_mib": 0, "parked": 0,
                "bytes": 322122547, "retained": 322122547, "evictions": 8, "dropped": 3, "refused": 0}
        row = self.draw(self.slot, self.gpu, conv)["cache"]
        self.assertIn("0 chat · 0.3 GiB / 12.0 GiB", row)                # the tier's occupancy beside its own cap
        self.assertIn("Retained K/V</dt><dd>0.3 GiB", row)               # the part of it that is not a chat
        self.assertIn("RAM tier eviction</dt><dd>8 evicted · 3 dropped", row)
        for renamed in ("Evicted to make room", "Disk losses", "Disk tier eviction"):
            self.assertNotIn(renamed, row)                               # the RAM row is not the disk tier's

    def test_a_quiet_tier_says_nothing_and_a_counters_row_belongs_to_its_own_tier(self):
        """The panel stays out of the way: every activity row is its tier's own, and a cache that has done nothing
        shows no activity row at all. Only a configured-off tier is said (`off`), never a quiet one."""
        quiet = {"parked": 0, "bytes": 0, "retained": 0, "evictions": 0, "dropped": 0, "refused": 0,
                 "restored": 0, "restored_ms": 0,
                 "disk_files": 0, "disk_bytes": 0, "disk_counted": 0, "disk_budget": 137438953472,
                 "disk_read_bytes": 0, "disk_written_bytes": 0, "disk_streamed_bytes": 0,
                 "disk_evicted": 0, "disk_dropped": 0, "disk_refused_budget": 0, "disk_refused_queue": 0,
                 "disk_refused_volume": 0}
        rows = ("<dt>Retained K/V</dt>", "<dt>RAM tier eviction</dt>", "<dt>RAM tier declines</dt>",
                "<dt>Disk I/O</dt>", "<dt>Disk tier eviction</dt>", "<dt>Disk tier declines</dt>")
        both_on = {"cache_mib": 12288, "cache_slots": 4, "disk_mib": 131072, **quiet}
        self.assertEqual(self.draw(self.slot, self.gpu, both_on)["cache"], "")     # both tiers up, nothing happened
        ram_off = self.draw(self.slot, self.gpu, {**both_on, "cache_mib": 0, "retained": 322122547})["cache"]
        self.assertIn('<dt>RAM tier</dt>', ram_off)                                # the off tier is said, not hidden
        self.assertIn('<dd class="off">off</dd>', ram_off)
        self.assertIn("<dt>Disk tier</dt>", ram_off)
        for gone in rows + ("<dt>Last restore</dt>",):                             # every counter here is zero
            self.assertNotIn(gone, ram_off)                                        # retained follows the RAM tier's state
        ram_only = self.draw(self.slot, self.gpu, {**both_on, "evictions": 3, "dropped": 1, "refused": 2,
                                                   "retained": 322122547})["cache"]
        self.assertIn("<dt>RAM tier eviction</dt>", ram_only)
        self.assertIn("<dt>RAM tier declines</dt>", ram_only)
        self.assertIn("<dt>Retained K/V</dt>", ram_only)
        for gone in ("<dt>Disk I/O</dt>", "<dt>Disk tier eviction</dt>", "<dt>Disk tier declines</dt>"):
            self.assertNotIn(gone, ram_only)                                       # the RAM tier's counts stay on its rows
        disk_only = self.draw(self.slot, self.gpu, {**both_on, "disk_read_bytes": 1073741824, "disk_evicted": 2,
                                                    "disk_refused_volume": 1})["cache"]
        self.assertIn("<dt>Disk I/O</dt>", disk_only)
        self.assertIn("<dt>Disk tier eviction</dt>", disk_only)
        self.assertIn("<dt>Disk tier declines</dt>", disk_only)
        for gone in ("<dt>Retained K/V</dt>", "<dt>RAM tier eviction</dt>", "<dt>RAM tier declines</dt>"):
            self.assertNotIn(gone, disk_only)
        restored = self.draw(self.slot, self.gpu, {**both_on, "restored": 1812, "restored_ms": 41.2})["cache"]
        self.assertIn("<dt>Last restore</dt>", restored)                 # a tier that only ever restored is still active
        for gone in rows:
            self.assertNotIn(gone, restored)
        # a seeded zero budget is said `off`; a tier the engine never reported is unknown, so it has no row
        unseeded = self.draw(self.slot, self.gpu, {"cache_mib": 6144, "cache_slots": 4, "parked": 2, "bytes": 5})["cache"]
        self.assertIn("<dt>RAM tier</dt>", unseeded)
        self.assertNotIn("<dt>Disk tier</dt>", unseeded)
        self.assertIn('<dt>Disk tier</dt><dd class="off">',
                      self.draw(self.slot, self.gpu, {**both_on, "disk_mib": 0})["cache"])

    def test_the_expert_map_without_a_per_expert_map_is_the_tier_split(self):
        out = self.draw(self.slot, self.gpu)
        self.assertEqual(out["split"], ["t0 flat"] * 9 + ["t2 flat"])
        self.assertEqual(out["empty"], ["off"] * 4)                      # no request yet: outlines, no made-up split

    def test_with_no_slot_up_the_cards_stay_quiet(self):
        out = self.draw(self.slot, self.gpu)
        self.assertIn("Slot 1", out["down"])
        self.assertIn("Slot 2", out["down"])
        self.assertNotIn("No model", out["down"])                       # no instructional line
        self.assertNotIn("No model loaded", APP_JS)
        self.assertEqual(out["lone"], ["a"])                             # a request in no slot ran in the only one

    def test_an_idle_slot_shows_its_last_request(self):
        out = self.draw(self.slot, self.gpu)["idle"]                     # the live shape of an idle slot in a 4-slot server
        for shown in ("209.7", "18,005", "100%", "18.2K", "70%", "2.5", "108"):
            self.assertIn(shown, out)

    def test_a_prompt_read_needs_real_reading_for_the_headline_and_the_best(self):
        out = self.draw(self.slot, self.gpu)
        self.assertEqual(out["headline"], "d")                           # a follow-up that read 36 tokens has no read rate
        self.assertEqual(out["best"], "d")                               # no best from the server: the fastest real read listed
        self.assertEqual(out["serverBest"], "s")

@unittest.skipUnless(NODE, "needs node")
class RequestsByModel(unittest.TestCase):
    """The Requests table names each row's model, and runs one Running row per generating model, only with two or more
    models loaded; with one it is the single model's table."""

    REQS = [{"id": "r_0002", "model": "Beta", "time": 1700000010, "path": "/v1/chat/completions", "output_tokens": 40,
             "decode_tok_s": 61.5, "duration_s": 1.2, "finish": "stop", "slot": 0},
            {"id": "r_0001", "model": "Alpha", "time": 1700000000, "path": "/v1/messages", "output_tokens": 30,
             "decode_tok_s": 88.0, "duration_s": 0.8, "finish": "stop", "slot": 0}]

    def table(self, live, reqs):
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as f:
            f.write(HARNESS)
        self.addCleanup(os.unlink, f.name)
        slot = {"id": 0, "n_ctx": 4096, "is_processing": False, "state": "idle", "tok_s": 0, "generated": 0, "prompt_tokens": 0}
        r = subprocess.run([NODE, f.name, str(ROOT / "serve" / "web" / "app.js")],
                           input=json.dumps({"slot": slot, "gpu": {"index": 0}, "reqs": [], "table": {"live": live, "reqs": reqs}}),
                           capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr)
        html = json.loads(r.stdout)["table"]
        head = re.findall(r"<th[^>]*>([^<]*)</th>", html.split("</thead>")[0])
        rows = [re.findall(r"<td[^>]*>(.*?)</td>", row) for row in re.findall(r"<tr[^>]*>(.*?)</tr>", html.split("<tbody>")[1])]
        return head, rows

    def test_two_models_each_run_its_own_running_row_and_every_row_names_its_model(self):
        live = {"state": "generating", "tok_s": 150.0, "generated": 70, "elapsed_s": 2.0,
                "models": [{"model": "Alpha", "state": "generating", "tok_s": 90.0, "generated": 50, "elapsed_s": 2.0},
                           {"model": "Beta", "state": "generating", "tok_s": 60.0, "generated": 20, "elapsed_s": 1.0},
                           {"model": "Gamma", "state": "idle", "tok_s": None, "generated": None, "elapsed_s": None}]}
        head, rows = self.table(live, self.REQS)
        self.assertEqual(head[:3], ["Time", "ID", "Model"])
        running = [r for r in rows if r[1] == "Running"]
        self.assertEqual([(r[2], r[-1]) for r in running], [("Alpha", "90.0"), ("Beta", "60.0")])   # each its own rate
        self.assertEqual([r[-2] for r in running], ["50", "20"])                                     # and token count
        self.assertNotIn("150.0", json.dumps(rows))                                                  # never the combined rate
        self.assertEqual([(r[1], r[2]) for r in rows if r[1] != "Running"], [("r_0002", "Beta"), ("r_0001", "Alpha")])

    def test_one_model_has_no_model_column_and_one_running_row(self):
        live = {"state": "generating", "tok_s": 90.0, "generated": 50, "elapsed_s": 2.0}
        head, rows = self.table(live, [{k: v for k, v in r.items() if k != "model"} for r in self.REQS])
        self.assertNotIn("Model", head)
        self.assertEqual([(r[1], r[-1]) for r in rows], [("Running", "90.0"), ("r_0002", "61.5"), ("r_0001", "88.0")])
        self.assertTrue(all(len(r) == len(head) for r in rows))


# app.js in node over the stub DOM, with fetch answering each post as `answer` says: the load and unload controls step by step
CONTROLS = HARNESS.split("const input =")[0] + r"""
const posts = [];
let answer = null;
ctx.fetch = (path, opts) => {           // the page's polls never answer; each post waits for the test
  if (!opts || opts.method !== "POST") return new Promise(() => {});
  posts.push(path); return new Promise(res => { answer = res; });
};
vm.runInNewContext(fs.readFileSync(process.argv.slice(2).find(p => p.endsWith("app.js")).replace(/app\.js$/, "topbar.js"), "utf8") + "\n" + fs.readFileSync(process.argv.slice(2).find(p => p.endsWith("app.js")).replace(/app\.js$/, "lock.js"), "utf8") + "\n" + unwrapApp(process.argv[2]) + `
  const models = (a, b) => [{ id: "A", status: { value: a } }, { id: "B", status: { value: b } }];
  const idle = { state: "idle", queued: 0 };
  const settleAll = async () => { for (let i = 0; i < 20; i++) await null; };     // let the post's answer run through
  globalThis.run = async (answer, posts) => {
    const out = {}, { control, settle, rowView, state } = BTBar;
    const power = ms => rowView(ms[0], { live: idle, busy: !!state().pending }).power;   // A's power icon, as the menu draws it
    control("v1/unload", "A"); control("v1/unload", "A"); control("v1/load", "B");
    out.unloadPosts = posts.length;
    out.during = power(models("loaded", "unloaded"));
    settle(models("loaded", "unloaded")); out.stillPending = !!state().pending;     // no answer yet: still in flight
    answer()({ ok: true, json: async () => ({}) }); await settleAll();
    settle(models("unloaded", "unloaded")); out.after = power(models("unloaded", "unloaded")); out.cleared = !state().pending;
    control("v1/unload", "A"); answer()({ ok: false, status: 409, json: async () => ({ error: { message: "a request is running" } }) });
    await settleAll();
    out.failedPending = !!state().pending; out.failed = state().failed && state().failed.text; out.restored = power(models("loaded", "unloaded"));
    control("v1/load", "B"); out.loadPending = state().pending && state().pending.path;
    settle(models("unloaded", "loading")); out.loadCleared = !state().pending;
    out.posts = posts.slice();
    const failed = id => power([{ id, status: { value: "failed", error: "not enough free VRAM" } }]);
    out.failedNoState = failed("A");                          // no state frame yet
    BTBar.update({ live: idle, models: [], startup: { state: "ready", failed: [{ model: "B", error: "no such file" }] } });
    out.failedLoad = failed("A"); out.refusedAtStart = failed("B");
    return out;
  };`, ctx);
ctx.run(() => answer, posts).then(o => process.stdout.write(JSON.stringify(o)));
"""


@unittest.skipUnless(NODE, "needs node")
class LoadControls(unittest.TestCase):
    """Unload and Load: one post per click, a word while in flight, settled by the models list, restored on a refusal."""

    def test_the_steps(self):
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as f:
            f.write(CONTROLS)
        self.addCleanup(os.unlink, f.name)
        r = subprocess.run([NODE, f.name, str(ROOT / "serve" / "web" / "app.js")], capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr)
        o = json.loads(r.stdout)
        self.assertEqual(o["unloadPosts"], 1)                            # repeated clicks and a load meanwhile post nothing
        self.assertEqual((o["during"]["off"], o["during"]["title"]), (True, "Unloading…"))
        self.assertTrue(o["stillPending"])
        self.assertEqual((o["after"]["act"], o["after"]["on"], o["after"]["off"]), ("rload", False, False))   # unloaded: Load
        self.assertTrue(o["cleared"])
        self.assertFalse(o["failedPending"])                             # refused: the icon is back, the error in the header
        self.assertEqual(o["failed"], "Unload failed: a request is running")
        self.assertEqual((o["restored"]["act"], o["restored"]["off"], o["restored"]["title"]), ("unrow", False, "Unload"))
        self.assertEqual(o["loadPending"], "v1/load")
        self.assertTrue(o["loadCleared"])                                # loading: the load bar takes over
        self.assertEqual(o["posts"], ["v1/unload", "v1/unload", "v1/load"])
        for k in ("failedNoState", "failedLoad"):                        # a load that failed can be tried again
            self.assertEqual((o[k]["act"], o[k]["off"], o[k]["title"]), ("rload", False, "Load"), k)
        self.assertTrue(o["refusedAtStart"]["off"])                      # refused by the start-up checks: stays off

    def test_asleep_and_parked_models(self):
        script = r"""
const fs = require("fs"), vm = require("vm"), { TextDecoder } = require("util");
""" + UNWRAP_JS + r"""function makeEl(tag = "div") {
  const classes = new Set(), attrs = {};
  const node = {
    tagName: tag.toUpperCase(), children: [], dataset: {}, style: {}, textContent: "", innerHTML: "", title: "", hidden: false, disabled: false,
    get className() { return [...classes].join(" "); },
    set className(v) { classes.clear(); String(v || "").split(/\s+/).filter(Boolean).forEach(c => classes.add(c)); },
    classList: {
      add: (...cs) => cs.forEach(c => classes.add(c)),
      remove: (...cs) => cs.forEach(c => classes.delete(c)),
      contains: c => classes.has(c),
      toggle: (c, f) => { const on = f === undefined ? !classes.has(c) : !!f; on ? classes.add(c) : classes.delete(c); return on; },
    },
    get firstElementChild() { return this.children[0] || null; },
    get lastElementChild() { return this.children[this.children.length - 1] || null; },
    get childElementCount() { return this.children.length; },
    get firstChild() { return this.children[0] || null; },
    append(...xs) { xs.forEach(x => { x.parentElement = this; this.children.push(x); }); },
    replaceChildren(...xs) { this.children = []; this.append(...xs); },
    remove() { if (this.parentElement) this.parentElement.children = this.parentElement.children.filter(x => x !== this); },
    setAttribute(k, v) { attrs[k] = String(v); },
    getAttribute(k) { return attrs[k] ?? null; },
    hasAttribute(k) { return Object.prototype.hasOwnProperty.call(attrs, k); },
    removeAttribute(k) { delete attrs[k]; },
    contains(x) { return x === this || this.children.some(c => c.contains(x)); },
    closest(sel) {
      if (sel.startsWith(".") && classes.has(sel.slice(1))) return this;
      return this.parentElement ? this.parentElement.closest(sel) : null;
    },
    querySelector(sel) {
      for (const c of this.children) {
        if ((sel.startsWith(".") && c.classList.contains(sel.slice(1))) || (sel.startsWith("#") && c.id === sel.slice(1))) return c;
        const hit = c.querySelector(sel);
        if (hit) return hit;
      }
      return null;
    },
    querySelectorAll() { return []; },
    addEventListener() {}, focus() {}, getBoundingClientRect: () => ({ width: 0, height: 0 }),
    getContext: () => ({ setTransform() {}, clearRect() {}, beginPath() {}, moveTo() {}, lineTo() {}, closePath() {}, fill() {} }),
  };
  return node;
}
const els = new Map();
const getEl = sel => {
  if (!els.has(sel)) {
    const n = makeEl();
    if (sel.startsWith("#")) n.id = sel.slice(1);
    if (sel === "#pbar") n.append(makeEl("i"));
    if (sel === "#tabs") n.append(makeEl("button"));
    els.set(sel, n);
  }
  return els.get(sel);
};
const posts = [];
const copied = [];
const ctx = {
  document: { querySelector: getEl, addEventListener() {}, createElement: makeEl, hidden: false, activeElement: null },
  navigator: { clipboard: { writeText: s => { copied.push(s); return Promise.resolve(); } } }, isSecureContext: true,
  sessionStorage: { getItem: () => null, setItem() {} }, location: { hash: "", host: "localhost" },
  fetch: (path, opts) => {
    if (!opts || opts.method !== "POST") return new Promise(() => {});
    posts.push({ path, body: JSON.parse(opts.body) });
    return new Promise(() => {});
  },
  ResizeObserver: class { observe() {} }, matchMedia: () => ({ matches: true }), requestAnimationFrame() {},
  setTimeout() { return 1; }, clearTimeout() {}, performance: { now: () => 0 }, devicePixelRatio: 1,
  window: { addEventListener() {} }, console,
  AbortController: class { constructor() { this.signal = { aborted: false }; } abort() { this.signal.aborted = true; } },
  TextDecoder, CSS: { escape: v => v }, setImmediate,
};
// app.js resolves UI strings through BTI18N; give the vm the English dictionary, as test_web_logs.cjs does
const enCtx = { window: {} };
vm.runInNewContext(fs.readFileSync(process.argv.slice(2).find(p => p.endsWith("app.js")).replace(/app\.js$/, "i18n-en.js"), "utf8"), enCtx);
const en = enCtx.window.BASALT_LOCALES.en;
ctx.BTI18N = {
  t: (key, params) => {
    let s = en.strings[key] || key;
    if (params) s = s.replace(/\{(\w+)\}/g, (m, k) => params[k] != null ? params[k] : m);
    return s;
  },
  stateLabel: s => en.states[s] || ((s || "idle").charAt(0).toUpperCase() + (s || "idle").slice(1)),
  num: (v, d) => v.toLocaleString("en-US", { minimumFractionDigits: d || 0, maximumFractionDigits: d || 0 }),
  date: (ts, opts) => new Date(ts).toLocaleDateString("en-US", opts),
  tag: "en-US", lang: "en", onChange() {}, apply() {},
};
vm.runInNewContext(fs.readFileSync(process.argv.slice(2).find(p => p.endsWith("app.js")).replace(/app\.js$/, "topbar.js"), "utf8") + "\n" + fs.readFileSync(process.argv.slice(2).find(p => p.endsWith("app.js")).replace(/app\.js$/, "lock.js"), "utf8") + "\n" + fs.readFileSync(process.argv[2], "utf8") + "\n" + unwrapApp(process.argv[3]) + `
  globalThis.done = (async () => {
  start();                                                   // shown: draws, and the log stream opens
  const idle = { state: "idle", queued: 0 }, loading = { state: "loading", queued: 0 }, asleep = { state: "asleep", queued: 0 };
  const parkedAndActive = [
    { id: "A", status: { value: "loaded" }, asleep: true, parked_mib: 3000 },
    { id: "B", status: { value: "loaded" }, asleep: false, parked_mib: null },
  ];
  const out = {};
  const handlers = {}, hdr = { innerHTML: "", addEventListener(k, f) { handlers[k] = f; }, contains: () => false, querySelector: () => null, querySelectorAll: () => [] };
  const click = dataset => handlers.click({ target: { closest: () => ({ dataset, getAttribute: () => null, disabled: false }), }, });
  // the open model menu: each row's label (name, status word) and its icons as "action [on|check] go|off"
  const rowsOf = h => h.split(/<div class="mi md\\b/).slice(1).map(r => ({
    label: (r.match(/aria-label="([^"]*)"/) || [])[1],
    icons: [...r.matchAll(/<button type="button" class="([^"]*)" data-k="[^"]*" data-act="([\\w-]+)" data-id="[^"]*"( aria-disabled="true")?/g)]
      .map(m => [m[2], m[1].split(" ").includes("on") ? "on" : "", m[3] ? "off" : "go"].filter(Boolean).join(" ")),
  }));
  const barName = () => (hdr.innerHTML.match(/<span class="mn[^"]*">([^<]*)</) || [])[1];
  BTBar.init(hdr, "console");
  BTBar.update({ live: idle, engine: { model: "B" }, models: parkedAndActive });
  click({ dd: "model" });
  out.rows = rowsOf(hdr.innerHTML);
  out.parkedBar = barName();                                   // a parked model is not counted as loaded
  click({ act: "rcopy", id: "B" });
  await new Promise(r => setImmediate(r));
  out.copied = copied.slice();
  out.copiedMarkup = hdr.innerHTML;
  out.postsAfterCopy = posts.length;
  click({ act: "rwake", id: "A" });                            // parked A: wakes via v1/load, which swaps it in
  out.postsAfterParkedClick = posts.slice();
  BTBar.settle(parkedAndActive);                               // still asleep: stays pending
  out.pendingWhileAsleep = !!BTBar.state().pending;
  BTBar.settle([
    { id: "A", status: { value: "loading" }, asleep: true, parked_mib: null },
    { id: "B", status: { value: "loaded" }, asleep: true, parked_mib: 3000 },
  ], true);
  out.clearedOnLoading = !BTBar.state().pending;
  BTBar.control("v1/load", "A");
  BTBar.settle([
    { id: "A", status: { value: "loaded" }, asleep: false, parked_mib: null },
    { id: "B", status: { value: "loaded" }, asleep: true, parked_mib: 3000 },
  ], true);
  out.clearedOnWake = !BTBar.state().pending;
  click({ act: "rsleep", id: "B" });                           // B is loaded and awake in the last state: sleep names it
  BTBar.settle([{ id: "B", status: { value: "loaded" }, asleep: true }]);
  click({ dd: "model" });
  const before = posts.length;
  click({ act: "unrow", id: "B" });                            // Unload goes at once: loading again undoes it
  out.unloadPosts = posts.slice(before);
  BTBar.settle([{ id: "B", status: { value: "unloaded" } }]);
  // two loaded, A serving: only A's Unload and Sleep are off, with the reason, and the bar counts the models
  BTBar.update({ live: idle, engine: { model: "B" }, models: [
    { id: "A", status: { value: "loaded" }, asleep: false, running: 1, queued: 0 },
    { id: "B", status: { value: "loaded" }, asleep: false, running: 0, queued: 0 },
    { id: "C", status: { value: "unloaded" }, asleep: false, running: 0, queued: 0 }] });
  click({ dd: "model" });
  out.busyRows = rowsOf(hdr.innerHTML);
  out.busyTitles = (hdr.innerHTML.match(/aria-disabled="true" title="A request is running or queued"/g) || []).length;
  out.twoBar = barName();
  click({ dd: "model" });
  const onlyParked = [
    { id: "A", status: { value: "loaded" }, asleep: true, parked_mib: 3000 },
    { id: "B", status: { value: "unloaded" }, asleep: false, parked_mib: null },
  ];
  M = { live: { state: "asleep", queued: 0, slots: { total: 1, active: 0 } }, engine: { model: "A" }, models: onlyParked };
  BTBar.update(M); draw();                                    // the shell hands each state to the bar, then to the view
  out.onlyParkedHeroEmpty = $(".hero").classList.contains("empty");
  out.onlyParkedState = hdr.innerHTML;
  const idleAsleep = [
    { id: "A", status: { value: "loaded" }, asleep: true },
    { id: "B", status: { value: "unloaded" }, asleep: false },
  ];
  BTBar.update({ live: asleep, engine: { model: "A" }, models: idleAsleep });
  click({ dd: "model" });
  out.idleAsleepRows = rowsOf(hdr.innerHTML);
  click({ act: "rwake", id: "A" });                            // asleep in its own process: wake names it
  out.posts = posts.slice();
  BTBar.update({ live: idle, engine: { model: "A" }, models: [
    { id: "A", status: { value: "loaded" }, asleep: false },
    { id: "A pi", parent: "A", status: { value: "loaded" }, asleep: false },
    { id: "B pi", parent: "B", status: { value: "unloaded" }, asleep: false },
  ] });
  click({ dd: "model" });
  out.adapterRows = rowsOf(hdr.innerHTML);                     // an adapter row has an adapter label instead of power/sleep icons
  out.adapterNames = hdr.innerHTML.split('<span class="nm"><span>').slice(1).map(s => s.split("</span>")[0]);
  out.adapterBadges = hdr.innerHTML.split(/<div class="mi md\\b/).slice(1).map(s => (s.match(/<span class="ad[^"]*">adapter<\\/span>/) || [null])[0]);
  out.adapterSub = hdr.innerHTML.split(/<div class="mi md/).slice(1).map(s => s.startsWith(' sub"'));
  globalThis.out = out;
  })();`, Object.assign(ctx, { posts, copied }));
ctx.done.then(() => process.stdout.write(JSON.stringify(ctx.out)), e => { console.error(e); process.exit(1); });
"""
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as f:
            f.write(script)
        self.addCleanup(os.unlink, f.name)
        r = subprocess.run([NODE, f.name, str(ROOT / "serve" / "web" / "logs.js"), str(ROOT / "serve" / "web" / "app.js")],
                           capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr)
        o = json.loads(r.stdout)
        self.assertEqual(o["rows"], [
            {"label": "A, Asleep", "icons": ["rcopy go", "unrow on go", "rwake on go"]},
            {"label": "B, Loaded", "icons": ["rcopy go", "unrow on go", "rsleep go"]},
        ])
        self.assertEqual(o["parkedBar"], "B")
        self.assertEqual(o["copied"], ["B"])
        self.assertEqual(o["postsAfterCopy"], 0)
        self.assertIn('class="tx ok" data-k="rcopy:B"', o["copiedMarkup"])
        self.assertIn('data-act="rcopy" data-id="B" title="B, Copy model name"', o["copiedMarkup"])
        self.assertIn('<span class="fx cp">Copied</span>', o["copiedMarkup"])
        self.assertEqual(o["postsAfterParkedClick"], [{"path": "v1/load", "body": {"model": "A"}}])
        self.assertTrue(o["pendingWhileAsleep"])
        self.assertTrue(o["clearedOnLoading"])
        self.assertTrue(o["clearedOnWake"])
        self.assertEqual(o["unloadPosts"], [{"path": "v1/unload", "body": {"model": "B"}}])
        self.assertEqual(o["busyRows"], [
            {"label": "A, Loaded", "icons": ["rcopy go", "unrow on off", "rsleep off"]},
            {"label": "B, Loaded", "icons": ["rcopy go", "unrow on go", "rsleep go"]},
            {"label": "C, Load", "icons": ["rcopy go", "rload go", "rsleep off"]},
        ])
        self.assertEqual(o["busyTitles"], 2)
        self.assertEqual(o["twoBar"], "2 models loaded")
        self.assertTrue(o["onlyParkedHeroEmpty"])
        self.assertIn("Select a model", o["onlyParkedState"])
        self.assertEqual(o["idleAsleepRows"], [
            {"label": "A, Asleep", "icons": ["rcopy go", "unrow on go", "rwake on go"]},
            {"label": "B, Load", "icons": ["rcopy go", "rload go", "rsleep off"]},
        ])
        self.assertEqual(o["posts"], [{"path": "v1/load", "body": {"model": "A"}}, {"path": "v1/load", "body": {"model": "A"}},
                                      {"path": "sleep", "body": {"model": "B"}},
                                      {"path": "v1/unload", "body": {"model": "B"}}, {"path": "wake", "body": {"model": "A"}}])
        self.assertEqual(o["adapterRows"], [
            {"label": "A, Loaded", "icons": ["rcopy go", "unrow on go", "rsleep go"]},
            {"label": "A pi (adapter), Loaded", "icons": ["rcopy go"]},
            {"label": "B pi (adapter), Load", "icons": ["rcopy go"]},
        ])
        self.assertEqual(o["adapterNames"], ["A", "A pi", "B pi"])
        self.assertEqual(o["adapterBadges"], [None, '<span class="ad on">adapter</span>', '<span class="ad">adapter</span>'])
        self.assertEqual(o["adapterSub"], [False, True, True])


class LogStreamAndLevels(unittest.TestCase):
    """Log SSE empty frames do not trigger reconnect loops, and server 'err' levels style, count and filter."""

    def test_css_matches_server_log_levels(self):
        self.assertIn(f"#log .{ERR} span, #log .{ERR} u", APP_CSS)
        self.assertIn(f"#log.warnonly > div:not(.{WARN}):not(.{ERR}):not(.empty)", APP_CSS)
        self.assertIn(f"#log > div:last-child:not(.{WARN}):not(.{ERR}):not(.empty) span", APP_CSS)
        self.assertIn(f'.ticker[data-lvl="{ERR}"] span', APP_CSS)
        self.assertNotIn("#log .error", APP_CSS)
        self.assertNotIn(":not(.error)", APP_CSS)
        self.assertNotIn('.ticker[data-lvl="error"]', APP_CSS)

    @unittest.skipUnless(NODE, "needs node")
    def test_empty_log_frames_and_err_level_handling(self):
        script = r"""
const fs = require("fs"), vm = require("vm"), { TextDecoder, TextEncoder } = require("util");
""" + UNWRAP_JS + r"""function makeEl(tag = "div") {
  const classes = new Set();
  const node = {
    tagName: tag.toUpperCase(), children: [], dataset: {}, style: {}, textContent: "", innerHTML: "", title: "", hidden: false,
    scrollTop: 0, scrollHeight: 0, clientHeight: 0,
    get className() { return [...classes].join(" "); },
    set className(v) { classes.clear(); String(v || "").split(/\s+/).filter(Boolean).forEach(c => classes.add(c)); },
    classList: {
      add: (...cs) => cs.forEach(c => classes.add(c)),
      remove: (...cs) => cs.forEach(c => classes.delete(c)),
      contains: c => classes.has(c),
      toggle: (c, f) => { const on = f === undefined ? !classes.has(c) : !!f; on ? classes.add(c) : classes.delete(c); return on; },
    },
    get childElementCount() { return this.children.length; },
    get firstChild() { return this.children[0] || null; },
    get firstElementChild() { return this.children[0] || null; },
    get lastElementChild() { return this.children[this.children.length - 1] || null; },
    append(...xs) { xs.forEach(x => { x.parentElement = this; this.children.push(x); }); },
    replaceChildren(...xs) { this.children = []; this.append(...xs); },
    remove() { if (this.parentElement) this.parentElement.children = this.parentElement.children.filter(x => x !== this); },
    querySelector(sel) {
      for (const c of this.children) {
        if (sel.startsWith(".") && c.classList.contains(sel.slice(1))) return c;
        const hit = c.querySelector(sel);
        if (hit) return hit;
      }
      return null;
    },
    querySelectorAll() { return []; },
    addEventListener() {}, setAttribute() {}, removeAttribute() {}, hasAttribute: () => false,
  };
  return node;
}
const els = new Map();
const getEl = sel => { if (!els.has(sel)) els.set(sel, makeEl()); return els.get(sel); };
const enc = new TextEncoder();
const streams = [], logPaths = [], timers = [];
function makeStream() {
  const q = []; let waiter = null, closed = false;
  const push = s => {
    const item = { value: enc.encode(s), done: false };
    if (waiter) { const w = waiter; waiter = null; w(item); } else q.push(item);
  };
  const close = () => {
    closed = true;
    if (waiter) { const w = waiter; waiter = null; w({ value: undefined, done: true }); }
  };
  const reader = {
    read() {
      if (q.length) return Promise.resolve(q.shift());
      if (closed) return Promise.resolve({ value: undefined, done: true });
      return new Promise(res => { waiter = res; });
    },
    cancel: () => Promise.resolve(),
    releaseLock() {},
  };
  return { push, close, response: { ok: true, status: 200, body: { getReader: () => reader } } };
}
const ctx = {
  document: { querySelector: getEl, addEventListener() {}, createElement: makeEl, hidden: false },
  sessionStorage: { getItem: () => null, setItem() {} }, location: { hash: "", host: "localhost" },
  fetch: path => {
    if (path.startsWith("api/logs/stream")) {
      logPaths.push(path);
      const st = makeStream();
      streams.push(st);
      return Promise.resolve(st.response);
    }
    return new Promise(() => {});
  },
  ResizeObserver: class { observe() {} }, matchMedia: () => ({ matches: true }), requestAnimationFrame() {},
  setTimeout: (fn, ms) => { timers.push({ fn, ms }); return timers.length; },
  clearTimeout() {}, performance: { now: () => 0 }, devicePixelRatio: 1,
  window: { addEventListener() {} }, console,
  AbortController: class { constructor() { this.signal = { aborted: false }; } abort() { this.signal.aborted = true; } },
  TextDecoder,
};
// app.js resolves UI strings through BTI18N; give the vm the English dictionary, as test_web_logs.cjs does
const enCtx = { window: {} };
vm.runInNewContext(fs.readFileSync(process.argv.slice(2).find(p => p.endsWith("app.js")).replace(/app\.js$/, "i18n-en.js"), "utf8"), enCtx);
const en = enCtx.window.BASALT_LOCALES.en;
ctx.BTI18N = {
  t: (key, params) => {
    let s = en.strings[key] || key;
    if (params) s = s.replace(/\{(\w+)\}/g, (m, k) => params[k] != null ? params[k] : m);
    return s;
  },
  stateLabel: s => en.states[s] || ((s || "idle").charAt(0).toUpperCase() + (s || "idle").slice(1)),
  num: (v, d) => v.toLocaleString("en-US", { minimumFractionDigits: d || 0, maximumFractionDigits: d || 0 }),
  date: (ts, opts) => new Date(ts).toLocaleDateString("en-US", opts),
  tag: "en-US", lang: "en", onChange() {}, apply() {},
};
vm.runInNewContext(fs.readFileSync(process.argv.slice(2).find(p => p.endsWith("app.js")).replace(/app\.js$/, "topbar.js"), "utf8") + "\n" + fs.readFileSync(process.argv.slice(2).find(p => p.endsWith("app.js")).replace(/app\.js$/, "lock.js"), "utf8") + "\n" + fs.readFileSync(process.argv[2], "utf8") + "\n" + unwrapApp(process.argv[3]) + `
  start();                                                   // shown: the log stream opens
  const flush = async () => { for (let i = 0; i < 20; i++) await null; };
  globalThis.run = async () => {
    const out = {};
    await flush();
    streams[0].push('event: logs\\ndata: {"lines":[],"next":0,"instance_id":"s1","reset":false,"dropped":false}\\n\\n');
    await flush();
    out.emptyInitial = {
      status: $("#log-status").textContent, retries: timers.length, lastLog, logInstance,
      placeholder: $("#log").children.map(c => c.textContent),
    };
    streams[0].push('event: logs\\ndata: ' + JSON.stringify({
      lines: [
        { id: 1, t: 1, src: "srv", lvl: "info", msg: "ready" },
        { id: 2, t: 2, src: "eng", lvl: "warn", msg: "low vram" },
        { id: 3, t: 3, src: "eng", lvl: "err", msg: "boom" },
      ],
      next: 3, instance_id: "s1", reset: false, dropped: false,
    }) + '\\n\\n');
    await flush();
    out.afterLines = {
      status: $("#log-status").textContent, retries: timers.length, logCount, warnCount,
      classes: $("#log").children.map(c => c.className),
      tickerLvl: $("#ticker").dataset.lvl,
      tickerHasBoom: $("#ticker-t").textContent.includes("boom"),
    };
    // Simulate disconnect + scheduled reconnect receiving an empty frame (no new lines)
    streams[0].close();
    await flush();
    out.afterClose = { status: $("#log-status").textContent, retries: timers.length };
    timers[timers.length - 1].fn();
    await flush();
    streams[1].push('event: logs\\ndata: {"lines":[],"next":3,"instance_id":"s1","reset":false,"dropped":false}\\n\\n');
    await flush();
    out.afterEmptyReconnect = {
      path: logPaths[1], status: $("#log-status").textContent, retries: timers.length,
      logCount, warnCount, tickerLvl: $("#ticker").dataset.lvl, lineCount: $("#log").children.length,
    };
    // Server restart with empty buffer
    streams[1].push('event: logs\\ndata: {"lines":[],"next":0,"instance_id":"s2","reset":true,"dropped":false}\\n\\n');
    await flush();
    out.afterEmptyReset = {
      status: $("#log-status").textContent, retries: timers.length, logCount, warnCount,
      lastLog, logInstance, tickerText: $("#ticker-t").textContent, tickerLvl: $("#ticker").dataset.lvl,
      placeholder: $("#log").children.map(c => c.textContent),
    };
    return out;
  };`, Object.assign(ctx, { streams, logPaths, timers }));
ctx.run().then(o => process.stdout.write(JSON.stringify(o)));
"""
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as f:
            f.write(script)
        self.addCleanup(os.unlink, f.name)
        r = subprocess.run([NODE, f.name, str(ROOT / "serve" / "web" / "logs.js"), str(ROOT / "serve" / "web" / "app.js")],
                           capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr)
        o = json.loads(r.stdout)
        self.assertEqual(o["emptyInitial"], {
            "status": "Live", "retries": 0, "lastLog": 0, "logInstance": "s1",
            "placeholder": ["No log lines yet."],
        })
        self.assertEqual(o["afterLines"], {
            "status": "Live", "retries": 0, "logCount": 3, "warnCount": 2,
            "classes": ["", "warn", "err"], "tickerLvl": "err", "tickerHasBoom": True,
        })
        self.assertEqual(o["afterClose"], {"status": "Disconnected; retrying", "retries": 1})
        self.assertEqual(o["afterEmptyReconnect"], {
            "path": "api/logs/stream?after=3&instance=s1", "status": "Live", "retries": 1,
            "logCount": 3, "warnCount": 2, "tickerLvl": "err", "lineCount": 3,
        })
        self.assertEqual(o["afterEmptyReset"], {
            "status": "Live", "retries": 1, "logCount": 0, "warnCount": 0,
            "lastLog": 0, "logInstance": "s2", "tickerText": "", "tickerLvl": "",
            "placeholder": ["The server restarted."],
        })

    def test_three_slot_grid_storage_guard_and_hardware_panel(self):
        self.assertIn(".scards.n3, .scards.n4", APP_CSS)
        self.assertIn(".scards.n2, .scards.n3, .scards.n4", APP_CSS)
        if not NODE:
            self.skipTest("needs node")
        script = r"""
const fs = require("fs"), vm = require("vm"), { TextDecoder } = require("util");
""" + UNWRAP_JS + r"""const els = new Map();
const makeEl = () => {
  const n = {
    children: [], dataset: {}, style: {}, textContent: "", innerHTML: "", title: "", hidden: false, value: "k1",
    classList: { toggle() {}, add() {}, remove() {} },
    addEventListener() {}, setAttribute() {}, removeAttribute() {}, hasAttribute: () => false,
    querySelector: () => null, querySelectorAll: () => [],
    append(...xs) { this.children.push(...xs); }, replaceChildren(...xs) { this.children = xs; },
    get firstElementChild() { return this.children[0] || { style: {} }; },
    get lastElementChild() { return this.children[this.children.length - 1] || { title: "" }; },
  };
  return n;
};
const getEl = sel => { if (!els.has(sel)) els.set(sel, makeEl()); return els.get(sel); };
const throwingStorage = {
  getItem() { throw new Error("SecurityError"); },
  setItem() { throw new Error("SecurityError"); },
};
const ctx = {
  document: { querySelector: getEl, addEventListener() {}, createElement: makeEl, hidden: false },
  sessionStorage: throwingStorage, location: { hash: "", host: "localhost" },
  fetch: () => new Promise(() => {}), ResizeObserver: class { observe() {} }, matchMedia: () => ({ matches: true }),
  requestAnimationFrame() {}, setTimeout() { return 1; }, clearTimeout() {}, performance: { now: () => 0 },
  devicePixelRatio: 1, window: { addEventListener() {} }, console,
  AbortController: class { constructor() { this.signal = { aborted: false }; } abort() { this.signal.aborted = true; } },
  TextDecoder,
};
// app.js resolves UI strings through BTI18N; give the vm the English dictionary, as test_web_logs.cjs does
const enCtx = { window: {} };
vm.runInNewContext(fs.readFileSync(process.argv.slice(2).find(p => p.endsWith("app.js")).replace(/app\.js$/, "i18n-en.js"), "utf8"), enCtx);
const en = enCtx.window.BASALT_LOCALES.en;
ctx.BTI18N = {
  t: (key, params) => {
    let s = en.strings[key] || key;
    if (params) s = s.replace(/\{(\w+)\}/g, (m, k) => params[k] != null ? params[k] : m);
    return s;
  },
  stateLabel: s => en.states[s] || ((s || "idle").charAt(0).toUpperCase() + (s || "idle").slice(1)),
  num: (v, d) => v.toLocaleString("en-US", { minimumFractionDigits: d || 0, maximumFractionDigits: d || 0 }),
  date: (ts, opts) => new Date(ts).toLocaleDateString("en-US", opts),
  tag: "en-US", lang: "en", onChange() {}, apply() {},
};
vm.runInNewContext(fs.readFileSync(process.argv.slice(2).find(p => p.endsWith("app.js")).replace(/app\.js$/, "topbar.js"), "utf8") + "\n" + "const BTLock = { key: () => \"k1\", show() {}, hide() {} };" + "\n" + fs.readFileSync(process.argv[2], "utf8") + "\n" + unwrapApp(process.argv[3]) + `
  setTab("hw");
  const GiB = 1024 ** 3;
  drawHw({ gpus: [], cpu: 25, cpu_ccd: [42.4, null, 0], ram_used: 60 * GiB, ram_total: 64 * GiB,
    ram_parts: { experts: 20 * GiB, other: 40 * GiB, page_cache: 16 * GiB } }, { gpus: [], cpu_name: "Test" }, { gpus: [] }, {});
  globalThis.out = { tab, apiKey: apiKey(), hwHtml: $("#p-hw").innerHTML };`, ctx);
process.stdout.write(JSON.stringify(ctx.out));
"""
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as f:
            f.write(script)
        self.addCleanup(os.unlink, f.name)
        r = subprocess.run([NODE, f.name, str(ROOT / "serve" / "web" / "logs.js"), str(ROOT / "serve" / "web" / "app.js")],
                           capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr)
        o = json.loads(r.stdout)
        self.assertEqual((o["tab"], o["apiKey"]), ("hw", "k1"))
        self.assertIn("<span>CCD 0</span>", o["hwHtml"])
        self.assertIn("<b>42%</b>", o["hwHtml"])
        self.assertIn("<span>CCD 1</span>", o["hwHtml"])
        self.assertIn("<b>-</b>", o["hwHtml"])
        self.assertIn("<span>CCD 2</span>", o["hwHtml"])
        self.assertIn("<b>0%</b>", o["hwHtml"])
        self.assertEqual(re.findall(r'title="([^"]+ [\d.]+ GiB)"', o["hwHtml"]),
                         ["Experts 20.0 GiB", "Other 40.0 GiB", "Available 4.0 GiB"])
        self.assertIn("<dt>Page cache</dt><dd>16.0", o["hwHtml"])

    def test_pricing_dialog_save_button_submits_form(self):
        if not NODE:
            self.skipTest("needs node")
        script = HARNESS.split("const input =")[0] + r"""
const created = [];
const posts = [];
const dlgState = { shown: 0, closed: 0 };
const inputs = { "#p-in": { value: "2.5", focus() {}, placeholder: "" }, "#p-out": { value: "10", placeholder: "" },
  "#p-cw": { value: "", placeholder: "" }, "#p-ch": { value: "0.5", placeholder: "" } };
const form = { onsubmit: null };
const msgEl = { textContent: "", className: "" };
let armed = false;
const resetBtn = { textContent: "", setAttribute() {},
  classList: { contains: () => armed, add() { armed = true; }, remove() { armed = false; } } };
const dlg = {
  id: "", className: "", innerHTML: "",
  addEventListener(name, fn) { this["on" + name] = fn; },
  showModal() { this.open = true; dlgState.shown++; },
  close() { this.open = false; dlgState.closed++; this.onclose(); },
  querySelectorAll: sel => sel === "input" ? Object.values(inputs) : [resetBtn],
};
ctx.document.body = { append(x) { created.push(x); } };
ctx.document.createElement = tag => tag === "dialog" ? dlg : el();
ctx.document.querySelector = sel => {
  if (sel === "#pricing-dlg") return created.includes(dlg) ? dlg : null;
  if (sel === "#p-form") return form;
  if (sel === "#p-msg") return msgEl;
  if (sel === "#p-reset") return resetBtn;
  if (inputs[sel]) return inputs[sel];
  return el();
};
ctx.fetch = async (path, opts) => {
  posts.push({ path, method: opts && opts.method, body: opts && opts.body ? JSON.parse(opts.body) : null });
  return { ok: true, status: 200, json: async () => ({}) };
};
vm.runInNewContext(fs.readFileSync(process.argv.slice(2).find(p => p.endsWith("app.js")).replace(/app\.js$/, "topbar.js"), "utf8") + "\n" + fs.readFileSync(process.argv.slice(2).find(p => p.endsWith("app.js")).replace(/app\.js$/, "lock.js"), "utf8") + "\n" + unwrapApp(process.argv[2]) + `
  globalThis.run = async () => {
    openPricing("A", { requests: 12 });
    let prevented = false;
    inputs["#p-in"].value = "3.25";
    inputs["#p-out"].value = "12.5";
    inputs["#p-cw"].value = "";
    inputs["#p-ch"].value = "0.75";
    form.onsubmit({ preventDefault() { prevented = true; } });
    for (let i = 0; i < 10; i++) await Promise.resolve();
    const saved = { html: dlg.innerHTML, shown: dlgState.shown, closed: dlgState.closed, prevented, posts: [...posts] };
    openPricing("A", { requests: 12 });
    const send = fetch;
    let release;
    fetch = (...args) => new Promise(resolve => { release = () => resolve(send(...args)); });
    const first = savePricing();
    dlg.close();
    openPricing("B", { requests: 45 });
    inputs["#p-in"].value = "21";
    const blocked = resetBtn.disabled;
    fetch = send;
    await savePricing();
    release();
    await first;
    const reopened = [dlg.open, inputs["#p-in"].value, blocked, resetBtn.disabled];
    resetTotals();
    await resetTotals();
    const later = posts.slice(1).map(p => [p.path, p.body.model]);
    const stale = [];
    for (const ok of [true, false]) {
      fetch = () => new Promise(resolve => { release = () => resolve({ ok, json: async () => ({ error: { message: "old" } }) }); });
      resetTotals();
      const pending = resetTotals();
      dlg.close();
      openPricing("C", { requests: 18 });
      dlg.onclose();     // delayed close from the previous opening
      release();
      await pending;
      stale.push([pricing.model, lastTotals.requests, msgEl.textContent, resetBtn.disabled]);
    }
    return { ...saved, reopened, later, stale };
  };`, Object.assign(ctx, { inputs, form, dlg, posts, dlgState, resetBtn, msgEl }));
ctx.run().then(o => process.stdout.write(JSON.stringify(o)));
"""
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as f:
            f.write(script)
        self.addCleanup(os.unlink, f.name)
        r = subprocess.run([NODE, f.name, str(ROOT / "serve" / "web" / "app.js")],
                           capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr)
        o = json.loads(r.stdout)
        self.assertIn('<button type="submit" class="price-save"', o["html"])
        self.assertNotIn('<button type="button" class="price-save"', o["html"])
        self.assertTrue(o["prevented"])
        self.assertEqual(o["stale"], [["C", 18, "", False]] * 2)
        self.assertEqual(o["reopened"], [True, "21", True, False])
        self.assertEqual(o["later"], [["api/pricing", "A"], ["api/totals-reset", "B"]])
        self.assertEqual((o["shown"], o["closed"]), (1, 1))
        self.assertEqual(o["posts"], [{
            "path": "api/pricing",
            "method": "POST",
            "body": {
                "model": "A",
                "cost_input_per_million": 3.25,
                "cost_output_per_million": 12.5,
                "cost_cache_write_per_million": None,
                "cost_cache_hit_per_million": 0.75,
            },
        }])
