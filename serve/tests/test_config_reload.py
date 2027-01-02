"""Live config file reload (serve/config_reload.py): classification, debounce, Kind 1/2/3, rollback and reporting."""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve.adapted import AdaptedService
from serve.config import build_parser, model_settings
from serve.config_diff import classify_changes
from serve.config_edit import ConfigEditor
from serve.config_reload import READ_RETRY_LIMIT, ConfigReloader
from serve.config_text import ConfigText
from serve.engine.errors import EngineStartError
from serve.engine.mock import MockEngine
from serve.engine.process import QUIT_DISK_S, QUIT_S
from serve.parking import ModelCache
from serve.prometheus import render_prometheus
from serve.router import Router
from serve.service import Service
from serve.startup import Shared
from serve.util.logbuf import LogBuffer
from serve.util.text import ByteTokenizer
from serve.util.ui_state import UIState


class _FakeProcessEngine:
    """ProcessEngine-shaped stub with mutable spawn, unload/discard/restart hooks and controllable failures."""

    RESTART_RETRY_S = 0.01

    def __init__(self, args: list[str], *, loaded: bool = True, fail_if=None, on_restart=None):
        self.spawn = ("fake-basalt", list(args), None, None, None)
        self.quit_s = QUIT_S
        self.configured_ctx = 8192
        self.conv_cfg = {"ram_mib": 0, "disk_mib": 0}
        self.ran_slots = 0
        self.batch = 0
        self.max_context = 8192
        self.known_ctx = 8192 if loaded else 0
        self.asleep = False
        self.unloaded = not loaded
        self._alive = loaded
        self.fail_if = fail_if
        self.on_restart = on_restart
        self.restarts: list[list[str]] = []
        self.unloads = 0
        self.discards = 0
        self.info: dict = {}
        self.load_status: dict = {}

    def alive(self) -> bool:
        return self._alive

    def unload(self) -> None:
        self.unloads += 1
        self._alive = False
        self.asleep = False
        self.unloaded = True

    def discard(self) -> None:
        self.discards += 1
        self._alive = False
        self.asleep = False
        self.unloaded = True

    def restart(self, tries: int = 3) -> None:
        args = list(self.spawn[1])
        self.restarts.append(args)
        if self.on_restart is not None:
            self.on_restart(args)
        if self.fail_if is not None and self.fail_if(args):
            self._alive = False
            raise EngineStartError("simulated OOM on new settings")
        self._alive = True
        self.unloaded = False
        self.asleep = False
        self.known_ctx = self.configured_ctx or 8192
        self.max_context = self.known_ctx

    def can_sleep(self) -> bool:
        return True

    def sleep(self, ram_check=None) -> None:
        self.asleep = True

    def wake(self, vram_check=None) -> None:
        self.asleep = False

    def held_mib(self) -> int:
        return 512

    def close(self) -> None:
        self._alive = False


class _FakeVision:
    def __init__(self, tag: str):
        self.tag = tag
        self.cache_limit = 1024 << 20
        self.unloaded = 0
        self.closed = 0
        self.restarted = 0
        self._alive = True

    def alive(self) -> bool:
        return self._alive

    def unload(self) -> None:
        self.unloaded += 1
        self._alive = False

    def restart(self) -> None:
        self.restarted += 1
        self._alive = True

    def close(self) -> None:
        self.closed += 1
        self._alive = False


class _Harness:
    """Builds a real ConfigReloader + Router + Services backed by a temp config file and no GPU."""

    def __init__(self, tmpdir: Path, cfg_obj: dict, *, cli_extra: list[str] | None = None,
                 engines: dict[str, _FakeProcessEngine] | None = None,
                 use_mock_engine: bool = True, cache_mib: int = 0, debounce_s: float = 0.0):
        self.dir = tmpdir
        self.path = tmpdir / "basalt_config.json"
        self._last_mtime_ns = 0
        self.write(cfg_obj)
        self.cli = ["--config", str(self.path), "--config-reload", *(cli_extra or [])]
        if use_mock_engine and "--mock-engine" not in self.cli:
            self.cli.append("--mock-engine")
        self.initial_bytes = self.path.read_bytes()
        self.initial_text = self.initial_bytes.decode("utf-8-sig")
        self.ap = build_parser()
        self.checked = model_settings(self.ap, self.cli, text=self.initial_text)
        self.shared = Shared(LogBuffer())
        self.shared.config_editor = ConfigEditor(str(self.path), self.cli)
        self.shared.config_text = ConfigText(self.shared.config_editor)

        self.services: list[Service] = []
        self.adapted: list[AdaptedService] = []
        self.cfgs: list[dict] = []
        self.replica_cfgs: dict[str, list[dict]] = {}
        tok = ByteTokenizer()
        tpl = type("_FakeTemplate", (), {"render": staticmethod(lambda *a, **kw: "")})()
        for a, _, file_eng, cli_eng in self.checked:
            name = a.alias or (Path(a.model).name if a.model else "basalt")
            eng = (engines or {}).get(name)
            if eng is None:
                eng = MockEngine(tok, ["ok"], batch=a.max_running or 0) if use_mock_engine else _FakeProcessEngine(
                    ["--model", a.model or "m.basalt", *file_eng, *cli_eng]
                )
            svc = Service(
                eng, tok, tpl, model_name=name, sampling_defaults=dict(a.sampling_launch),
                fit_max_tokens=a.fit_max_tokens, grammar=a.grammar, grammar_engine=True,
                more_samplers=a.more_samplers == "on", gbnf_grammar=a.gbnf_grammar == "on",
            )
            svc.idle_unload_s = a.idle_unload or 0
            svc.idle_sleep_s = a.idle_sleep or 0
            svc.min_free_vram_mib = a.min_free_vram_mib or 0
            svc.reasoning_budget_tokens = a.reasoning_budget_tokens or 0
            svc.reasoning_wrap_up_mode = a.reasoning_wrap_up
            svc.max_output_tokens = a.max_output_tokens or 0
            svc.answer_room = a.answer_room
            svc.reasoning_effort = a.reasoning_effort
            svc.terse = a.terse
            svc.thinking_loop_tokens = a.thinking_loop_tokens
            svc.thinking_max_codeblocks = a.thinking_max_codeblocks
            svc.force_call_on_reopen = a.force_call_on_reopen
            svc.cost_input_per_million = float(a.cost_in)
            svc.cost_output_per_million = float(a.cost_out)
            svc.cost_cache_write_per_million = a.cost_cache_write
            svc.cost_cache_hit_per_million = a.cost_cache_hit
            svc.gpu_indices = [0]
            svc.gpu_index = 0
            svc.vision_card = None
            svc.kv_formats = None
            svc.card = {"gpus": 1, "gpu_ids": [0]}
            self.services.append(svc)
            for entry, own in getattr(a, "adapters", ()):
                self.adapted.append(AdaptedService(svc, entry.alias, entry.name, {
                    "sampling_defaults": dict(own.sampling_launch),
                    "max_output_tokens": own.max_output_tokens or 0,
                    "fit_max_tokens": own.fit_max_tokens,
                    "reasoning_budget_tokens": own.reasoning_budget_tokens or 0,
                    "reasoning_wrap_up_mode": own.reasoning_wrap_up,
                    "answer_room": own.answer_room,
                    "reasoning_effort": own.reasoning_effort,
                    "thinking_loop_tokens": own.thinking_loop_tokens,
                    "thinking_max_codeblocks": own.thinking_max_codeblocks,
                }))
            cfg = {"model_name": name, "args": ["--model", a.model or "m.basalt", *file_eng, *cli_eng]}
            self.cfgs.append(cfg)
            self.replica_cfgs[name] = [cfg]

        self.router = Router(self.services, cache_mib=cache_mib, shared=self.shared,
                             max_loaded=self.checked[0][0].max_loaded_models)
        self.router.adapted = self.adapted
        if len(self.services) > 1:
            for svc in self.services:
                if svc.loaded():
                    self.router.active[svc] = None
        self.reloader = ConfigReloader(
            str(self.path), self.cli, self.router, engine_bin=None, known={"--adapter", "--grammar", "--more-samplers", "--kv", "--max-context", "--spec", "--conversation-cache-dir", "--conversation-cache-disk-mib"},
            initial_text=self.initial_text, initial_bytes=self.initial_bytes, initial_checked=self.checked, initial_cfgs=self.cfgs,
            initial_replica_cfgs=self.replica_cfgs, poll_s=0.02, debounce_s=debounce_s, shared=self.shared,
        )
        self.shared.config_reloader = self.reloader
        self.shared.config_text.reloader = self.reloader

    def write(self, obj: dict | str | bytes) -> None:
        if isinstance(obj, bytes):
            self.path.write_bytes(obj)
        else:
            text = obj if isinstance(obj, str) else json.dumps(obj, indent=2)
            self.path.write_text(text, encoding="utf-8")
        # Monotonically advance mtime so equal-length writes within the same filesystem tick are always detected.
        st = os.stat(self.path)
        target_ns = max(st.st_mtime_ns, self._last_mtime_ns) + 5_000_000
        os.utime(self.path, ns=(st.st_atime_ns, target_ns))
        self._last_mtime_ns = target_ns

    def tick(self) -> None:
        # Two ticks pass debounce_s=0 (first sees new hash, second confirms stable).
        self.reloader.poll_once()
        self.reloader.poll_once()


class TestWatcherAndKind1(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_edit_written_during_startup_is_detected_on_first_poll(self):
        path = self.tmp / "basalt_config.json"
        init_obj = {"version": 2, "models": [{"model": "a.basalt", "alias": "alpha", "temperature": 0.6}]}
        path.write_text(json.dumps(init_obj), encoding="utf-8")
        init_bytes = path.read_bytes()
        init_text = init_bytes.decode("utf-8-sig")
        cli = ["--config", str(path), "--config-reload", "--mock-engine"]
        checked = model_settings(build_parser(), cli, text=init_text)
        a = checked[0][0]
        tok = ByteTokenizer()
        tpl = type("_FakeTemplate", (), {"render": staticmethod(lambda *args, **kw: "")})()
        svc = Service(MockEngine(tok, ["ok"]), tok, tpl, model_name="alpha", sampling_defaults=dict(a.sampling_launch))
        svc.gpu_indices, svc.gpu_index, svc.vision_card, svc.kv_formats, svc.card = [0], 0, None, None, {"gpus": 1}
        router = Router([svc], shared=Shared(LogBuffer()))
        # Edit the file on disk BEFORE ConfigReloader is constructed (simulating an edit during startup checks).
        path.write_text(json.dumps({"version": 2, "models": [{"model": "a.basalt", "alias": "alpha", "temperature": 0.9}]}),
                        encoding="utf-8")
        reloader = ConfigReloader(
            str(path), cli, router, initial_text=init_text, initial_bytes=init_bytes,
            initial_checked=checked, initial_cfgs=[{"model_name": "alpha", "args": []}],
            initial_replica_cfgs={"alpha": [{"model_name": "alpha", "args": []}]}, debounce_s=0.0,
        )
        reloader.poll_once()
        reloader.poll_once()
        self.assertEqual(svc.sampling_defaults["temperature"], 0.9)

    def test_debounce_waits_until_file_stabilizes(self):
        h = _Harness(self.tmp, {"version": 2, "models": [{"model": "a.basalt", "alias": "alpha", "temperature": 0.6}]},
                     debounce_s=0.15)
        h.write({"version": 2, "models": [{"model": "a.basalt", "alias": "alpha", "temperature": 0.9}]})
        h.reloader.poll_once()   # first sight starts debounce timer
        h.reloader.poll_once()   # too soon
        self.assertEqual(h.services[0].sampling_defaults["temperature"], 0.6)
        time.sleep(0.18)
        h.reloader.poll_once()
        self.assertEqual(h.services[0].sampling_defaults["temperature"], 0.9)

    def test_restoring_the_same_file_clears_only_the_read_error(self):
        h = _Harness(self.tmp, {"version": 2, "models": [{"model": "a.basalt", "alias": "alpha"}]})
        for invalid in (False, True):
            if invalid:
                h.write("{ invalid json")
            h.tick()
            before = h.reloader.pending_config()
            key = h.reloader.status_key()
            moved = h.path.rename(self.tmp / "moved")
            for _ in range(READ_RETRY_LIMIT):
                h.reloader.poll_once()
            self.assertIn("cannot read", h.reloader.pending_config()["error"])
            moved.rename(h.path)   # same content, mtime and inode
            h.reloader.poll_once()
            self.assertEqual(h.reloader.pending_config(), before)
            self.assertEqual(h.reloader.status_key(), key)
            self.assertEqual(h.reloader.needs_restart(), invalid)

    def test_bad_json_and_invalid_settings_keep_running_config_and_recover(self):
        h = _Harness(self.tmp, {"version": 2, "models": [{"model": "a.basalt", "alias": "alpha", "temperature": 0.6}]})
        h.write("{ invalid json")
        h.tick()
        self.assertEqual(h.services[0].sampling_defaults["temperature"], 0.6)
        pending = h.reloader.pending_config()
        self.assertIsNotNone(pending)
        self.assertIn("not valid JSON", pending["error"])
        self.assertTrue(h.shared.config_text.pending())

        # Invalid option: more-samplers off with tfs set.
        h.write({"version": 2, "server": {"tfs": 0.95}, "models": [{"model": "a.basalt", "alias": "alpha"}]})
        h.tick()
        self.assertIn("more-samplers", h.reloader.pending_config()["error"])
        self.assertEqual(h.services[0].sampling_defaults["temperature"], 0.6)

        # Fixing the file clears the error and applies the live change.
        h.write({"version": 2, "models": [{"model": "a.basalt", "alias": "alpha", "temperature": 0.8}]})
        h.tick()
        self.assertIsNone(h.reloader.pending_config())
        self.assertEqual(h.services[0].sampling_defaults["temperature"], 0.8)
        self.assertFalse(h.shared.config_text.pending())

    def test_invalid_utf8_bytes_are_ignored_without_crash_and_recover(self):
        h = _Harness(self.tmp, {"version": 2, "models": [{"model": "a.basalt", "alias": "alpha", "temperature": 0.6}]})
        h.write(b"\xff\xfe\x00invalid-utf16-bytes")
        h.tick()
        self.assertEqual(h.services[0].sampling_defaults["temperature"], 0.6)
        pending = h.reloader.pending_config()
        self.assertIsNotNone(pending)
        self.assertIn("UTF-8", pending["error"])

        # Writing valid UTF-8 with BOM restores normal reloading.
        good = json.dumps({"version": 2, "models": [{"model": "a.basalt", "alias": "alpha", "temperature": 0.75}]})
        h.write(good.encode("utf-8-sig"))
        h.tick()
        self.assertEqual(h.services[0].sampling_defaults["temperature"], 0.75)
        self.assertIsNone(h.reloader.pending_config())

    def test_cli_flags_override_config_file_on_reload(self):
        h = _Harness(
            self.tmp,
            {"version": 2, "models": [{"model": "a.basalt", "alias": "alpha", "temperature": 0.6}]},
            cli_extra=["--temperature", "0.2"],
        )
        self.assertEqual(h.services[0].sampling_defaults["temperature"], 0.2)
        h.write({"version": 2, "models": [{"model": "a.basalt", "alias": "alpha", "temperature": 0.9}]})
        h.tick()
        self.assertEqual(h.services[0].sampling_defaults["temperature"], 0.2)
        self.assertIsNone(h.reloader.pending_config())
        self.assertFalse(h.shared.config_text.pending())

    def test_kind1_live_settings_apply_without_engine_restart_and_preserve_untouched_pricing(self):
        eng = _FakeProcessEngine(["--model", "a.basalt"], loaded=True)
        h = _Harness(
            self.tmp,
            {"version": 2, "server": {"cost-in": 1.0, "cost-out": 2.0},
             "models": [{"model": "a.basalt", "alias": "alpha", "temperature": 0.7, "reasoning-budget-tokens": 1000}]},
            engines={"alpha": eng},
        )
        svc = h.services[0]
        # Simulate a runtime POST /api/pricing edit to cost_output_per_million while file still says 2.0.
        svc.cost_output_per_million = 9.5
        h.write({
            "version": 2,
            "server": {"cost-in": 1.5, "cost-out": 2.0, "force-call-on-reopen": True},
            "models": [{
                "model": "a.basalt", "alias": "alpha",
                "temperature": 0.4, "top-p": 0.9, "reasoning-budget-tokens": 4096,
                "reasoning-wrap-up": "bare", "answer-room": 512, "reasoning-effort": "low",
                "terse": True, "thinking-loop-tokens": 64, "thinking-max-codeblocks": 5,
                "max-output-tokens": 2048, "fit-max-tokens": True, "grammar": False, "min-free-vram-mib": 2048,
                "video-max-tokens": 4096,
            }],
        })
        h.tick()
        self.assertEqual(eng.unloads, 0)
        self.assertEqual(eng.restarts, [])
        self.assertEqual(svc.sampling_defaults["temperature"], 0.4)
        self.assertEqual(svc.sampling_defaults["top_p"], 0.9)
        self.assertEqual(svc.reasoning_budget_tokens, 4096)
        self.assertEqual(svc.reasoning_wrap_up_mode, "bare")
        self.assertEqual(svc.answer_room, 512)
        self.assertEqual(svc.reasoning_effort, "low")
        self.assertTrue(svc.terse)
        self.assertEqual(svc.thinking_loop_tokens, 64)
        self.assertEqual(svc.thinking_max_codeblocks, 5)
        self.assertTrue(svc.force_call_on_reopen)
        self.assertEqual(svc.max_output_tokens, 2048)
        self.assertTrue(svc.fit_max_tokens)
        self.assertFalse(svc.grammar)
        self.assertEqual(svc.min_free_vram_mib, 2048)
        self.assertEqual(svc.video_max_tokens, 4096)
        self.assertEqual(svc.cost_input_per_million, 1.5)
        self.assertEqual(svc.cost_output_per_million, 9.5)   # untouched in config file -> preserved
        self.assertIsNone(h.reloader.pending_config())
        self.assertFalse(h.shared.config_text.pending())

    def test_idle_timers_enable_disable_and_do_not_unload_when_zeroed(self):
        eng = _FakeProcessEngine(["--model", "a.basalt"], loaded=True)
        h = _Harness(self.tmp, {"version": 2, "models": [{"model": "a.basalt", "alias": "alpha"}]},
                     engines={"alpha": eng})
        svc = h.services[0]
        svc.start_idle_unload(unloader=lambda idle_for=None: h.router.unload(svc, idle_for=idle_for))
        self.assertFalse(getattr(svc, "_idle_unload_started", False))

        # Enable from 0 -> 120 starts the background thread once.
        h.write({"version": 2, "models": [{"model": "a.basalt", "alias": "alpha", "idle-unload": 120}]})
        h.tick()
        self.assertEqual(svc.idle_unload_s, 120)
        self.assertTrue(getattr(svc, "_idle_unload_started", False))

        # Disable 120 -> 0 must not unload the engine.
        h.write({"version": 2, "models": [{"model": "a.basalt", "alias": "alpha", "idle-unload": 0}]})
        h.tick()
        self.assertEqual(svc.idle_unload_s, 0)
        self.assertEqual(eng.unloads, 0)
        svc.stop()

    def test_adapted_view_live_settings_reload_in_place(self):
        h = _Harness(self.tmp, {
            "version": 2,
            "models": [
                {"model": "a.basalt", "alias": "base", "temperature": 0.7},
                {"base": "base", "alias": "steered", "adapter": "a.gguf", "temperature": 0.2, "reasoning-effort": "low"},
            ],
        })
        view = h.adapted[0]
        self.assertEqual(view.sampling_defaults["temperature"], 0.2)
        h.write({
            "version": 2,
            "models": [
                {"model": "a.basalt", "alias": "base", "temperature": 0.7},
                {"base": "base", "alias": "steered", "adapter": "a.gguf", "temperature": 0.5, "reasoning-effort": "high", "max-output-tokens": 1024},
            ],
        })
        h.tick()
        self.assertEqual(view.sampling_defaults["temperature"], 0.5)
        self.assertEqual(view.reasoning_effort, "high")
        self.assertEqual(view.max_output_tokens, 1024)
        self.assertIsNone(h.reloader.pending_config())


class TestKind2IdleAndRollback(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _patch_non_mock_reload(self, engine_bin: str = "fake-basalt"):
        """Patch check_model/plan_of so Kind-2 tests can exercise full ProcessEngine spawn updates without a GPU."""
        def fake_plan(a, file_eng, cli_eng):
            return {"devices": "0", "cards": [{"smi": 0, "visible": 0}], "kv": ["fp16", "int8"], "spec": 8}

        def fake_check(a, file_eng, cli_eng, used, known, plan):
            name = a.alias or Path(a.model).name
            args = ["--model", a.model, *file_eng, *cli_eng]
            cfg = {"model_name": name, "args": args, "gpu": "0", "gpu_smi": [0], "kv": ["fp16", "int8"],
                   "items": [], "start_lines": []}
            if a.vision != "off":
                cfg["vision"] = {"mode": a.vision, "vision_bin": a.vision_exe or "basalt-vision",
                                 "model": a.model, "gpu": a.vision.isdigit()}
            return cfg

        return (
            mock.patch("serve.server.plan_of", side_effect=fake_plan),
            mock.patch("serve.server.check_model", side_effect=fake_check),
            mock.patch("serve.config_reload.model_file_problems", return_value=[]),
            mock.patch("serve.config_reload.check_start", return_value=None),
        )

    def test_kind2_waits_for_idle_then_replaces_spawn_and_updates_engine_fields(self):
        pack = self.tmp / "a.basalt"
        pack.write_bytes(b"pack")
        eng = _FakeProcessEngine(["--model", str(pack), "--kv", "fp16", "--max-context", "8192"], loaded=True)
        h = _Harness(
            self.tmp,
            {"version": 2, "models": [{"model": str(pack), "alias": "alpha", "kv": "fp16", "max-context": 8192}]},
            cli_extra=["--engine-bin", "fake-basalt"], engines={"alpha": eng}, use_mock_engine=False,
        )
        svc = h.services[0]
        # Hold an active turn on the router so alpha is busy.
        turn = h.router.join(svc, generation=True)
        h.router.wait(turn, 5.0)

        p1, p2, p3, p4 = self._patch_non_mock_reload()
        with p1, p2, p3, p4:
            h.write({
                "version": 2,
                "models": [{
                    "model": str(pack), "alias": "alpha",
                    "kv": "int8", "max-context": 65536, "conversation-cache-dir": str(self.tmp),
                    "conversation-cache-disk-mib": 1024,
                }],
            })
            h.tick()
            # Busy: must stay queued, engine untouched.
            self.assertEqual(eng.unloads, 0)
            self.assertEqual(h.reloader.pending_config()["waiting_models"], ["alpha"])

            # Release the request -> next poll reloads cleanly.
            h.router.leave(turn)
            h.reloader.poll_once()

        self.assertEqual(eng.unloads, 1)
        self.assertEqual(len(eng.restarts), 1)
        self.assertIn("--kv", eng.spawn[1])
        self.assertIn("int8", eng.spawn[1])
        self.assertIn("65536", eng.spawn[1])
        self.assertEqual(eng.configured_ctx, 65536)
        self.assertEqual(eng.quit_s, QUIT_DISK_S)
        self.assertEqual(svc.card.get("kv"), "int8")
        self.assertIsNone(h.reloader.pending_config())
        self.assertFalse(h.shared.config_text.pending())

    def test_request_arriving_during_kind2_swap_waits_for_new_engine(self):
        pack = self.tmp / "a.basalt"
        pack.write_bytes(b"pack")
        started_reload = threading.Event()
        finish_reload = threading.Event()

        def on_restart(args):
            started_reload.set()
            finish_reload.wait(timeout=5)

        eng = _FakeProcessEngine(["--model", str(pack), "--kv", "fp16"], loaded=True, on_restart=on_restart)
        h = _Harness(
            self.tmp,
            {"version": 2, "models": [{"model": str(pack), "alias": "alpha", "kv": "fp16"}]},
            cli_extra=["--engine-bin", "fake-basalt"], engines={"alpha": eng}, use_mock_engine=False,
        )
        self.addCleanup(h.router.stop)
        svc = h.services[0]
        p1, p2, p3, p4 = self._patch_non_mock_reload()

        with p1, p2, p3, p4:
            h.write({"version": 2, "models": [{"model": str(pack), "alias": "alpha", "kv": "int8"}]})
            reload_thread = threading.Thread(target=h.tick)
            seen_args = []

            def requester():
                t = h.router.join(svc, generation=True)
                h.router.wait(t, 5.0)
                seen_args.append(list(eng.spawn[1]))
                h.router.leave(t)

            req_thread = threading.Thread(target=requester)
            reload_thread.start()
            try:
                self.assertTrue(started_reload.wait(timeout=3))
                req_thread.start()
                time.sleep(0.05)
                self.assertEqual(seen_args, [])   # blocked while swap is in progress
            finally:
                finish_reload.set()
                reload_thread.join(timeout=5)
                if req_thread.is_alive():
                    req_thread.join(timeout=5)

        self.assertEqual(len(seen_args), 1)
        self.assertIn("int8", seen_args[0])

    def test_parked_model_is_updated_without_waking_and_unloaded_stays_unloaded(self):
        pack_a, pack_b = self.tmp / "a.basalt", self.tmp / "b.basalt"
        pack_a.write_bytes(b"a")
        pack_b.write_bytes(b"b")
        eng_a = _FakeProcessEngine(["--model", str(pack_a), "--kv", "fp16"], loaded=True)
        eng_b = _FakeProcessEngine(["--model", str(pack_b), "--kv", "fp16"], loaded=True)
        eng_b.asleep = True   # parked in ModelCache
        h = _Harness(
            self.tmp,
            {"version": 2, "engine": {"kv": "fp16"},
             "models": [{"model": str(pack_a), "alias": "alpha"}, {"model": str(pack_b), "alias": "beta"}]},
            cli_extra=["--engine-bin", "fake-basalt"], engines={"alpha": eng_a, "beta": eng_b},
            use_mock_engine=False, cache_mib=0,
        )
        svc_a, svc_b = h.services
        h.router.active.clear()
        h.router.active[svc_a] = None
        h.router.cache = ModelCache(4096)
        h.router.cache.add(svc_b, 512)

        p1, p2, p3, p4 = self._patch_non_mock_reload()
        with p1, p2, p3, p4:
            h.write({
                "version": 2, "engine": {"kv": "int8"},
                "models": [{"model": str(pack_a), "alias": "alpha"}, {"model": str(pack_b), "alias": "beta"}],
            })
            h.tick()

        # alpha was loaded & awake -> reloaded; beta was parked -> evicted & updated, NOT woken or restarted.
        self.assertEqual(len(eng_a.restarts), 1)
        self.assertIn("int8", eng_a.spawn[1])
        self.assertEqual(eng_b.discards, 1)
        self.assertEqual(eng_b.restarts, [])
        self.assertNotIn(svc_b, h.router.cache)
        self.assertIn("int8", eng_b.spawn[1])

    def test_failed_kind2_reload_rolls_back_and_does_not_retry_same_bad_hash(self):
        pack = self.tmp / "a.basalt"
        pack.write_bytes(b"a")
        eng = _FakeProcessEngine(
            ["--model", str(pack), "--max-context", "8192"], loaded=True,
            fail_if=lambda args: "999999" in args,
        )
        old_vis = _FakeVision("old")
        h = _Harness(
            self.tmp,
            {"version": 2, "models": [{"model": str(pack), "alias": "alpha", "max-context": 8192}]},
            cli_extra=["--engine-bin", "fake-basalt"], engines={"alpha": eng}, use_mock_engine=False,
        )
        svc = h.services[0]
        svc.vision = old_vis
        h.reloader._verified["alpha"] = (h.reloader._verified["alpha"][0], h.reloader._verified["alpha"][1], [old_vis])

        p1, p2, p3, p4 = self._patch_non_mock_reload()
        with p1, p2, p3, p4:
            h.write({"version": 2, "models": [{"model": str(pack), "alias": "alpha", "max-context": 999999}]})
            h.tick()

            # Failed new config rolled back to 8192 and reloaded it cleanly.
            self.assertEqual(len(eng.restarts), 2)
            self.assertIn("999999", eng.restarts[0])
            self.assertIn("8192", eng.restarts[1])
            self.assertTrue(eng.alive())
            self.assertIs(svc.vision, old_vis)
            self.assertEqual(old_vis.closed, 0)
            self.assertIn("simulated OOM", h.reloader.pending_config()["error"])
            self.assertIn("simulated OOM", h.router.errors[id(svc)])

            # Subsequent ticks with unchanged file must NOT retry the failed reload.
            h.reloader.poll_once()
            h.reloader.poll_once()
            self.assertEqual(len(eng.restarts), 2)

            # A subsequent valid edit clears the error and applies cleanly.
            h.write({"version": 2, "models": [{"model": str(pack), "alias": "alpha", "max-context": 16384}]})
            h.tick()
            self.assertEqual(len(eng.restarts), 3)
            self.assertIn("16384", eng.spawn[1])
            self.assertIsNone(h.reloader.pending_config())
            self.assertNotIn(id(svc), h.router.errors)

    def test_lazy_rollback_recovers_to_verified_config_across_consecutive_edits(self):
        pack = self.tmp / "a.basalt"
        pack.write_bytes(b"a")
        eng = _FakeProcessEngine(
            ["--model", str(pack), "--max-context", "8192"], loaded=False,
            fail_if=lambda args: "999999" in args,
        )
        h = _Harness(
            self.tmp,
            {"version": 2, "models": [{"model": str(pack), "alias": "alpha", "max-context": 8192}]},
            cli_extra=["--engine-bin", "fake-basalt"], engines={"alpha": eng}, use_mock_engine=False,
        )
        svc = h.services[0]
        p1, p2, p3, p4 = self._patch_non_mock_reload()
        with p1, p2, p3, p4:
            # Edit 1 (unloaded -> lazy, unverified): 8192 -> 16384.
            h.write({"version": 2, "models": [{"model": str(pack), "alias": "alpha", "max-context": 16384}]})
            h.tick()
            self.assertEqual(eng.restarts, [])
            self.assertIn("16384", eng.spawn[1])

            # Edit 2 (still unloaded -> lazy): 16384 -> 999999 (will fail on load).
            h.write({"version": 2, "models": [{"model": str(pack), "alias": "alpha", "max-context": 999999}]})
            h.tick()
            self.assertEqual(eng.restarts, [])
            self.assertIn("999999", eng.spawn[1])

            # First load fails on 999999 and rolls back to verified 8192 (not unverified 16384).
            svc.load()
            self.assertTrue(eng.alive())
            self.assertIn("8192", eng.spawn[1])
            self.assertIn("simulated OOM", h.reloader.pending_config()["error"])

    def test_deferred_sampling_waits_for_more_samplers_engine_swap(self):
        pack = self.tmp / "a.basalt"
        pack.write_bytes(b"a")
        eng = _FakeProcessEngine(["--model", str(pack)], loaded=True)
        h = _Harness(
            self.tmp,
            {"version": 2, "models": [{"model": str(pack), "alias": "alpha"}]},
            cli_extra=["--engine-bin", "fake-basalt"], engines={"alpha": eng}, use_mock_engine=False,
        )
        svc = h.services[0]
        turn = h.router.join(svc, generation=True)
        h.router.wait(turn, 5.0)

        p1, p2, p3, p4 = self._patch_non_mock_reload()
        with p1, p2, p3, p4:
            h.write({
                "version": 2,
                "server": {"more-samplers": "on", "tfs": 0.9},
                "models": [{"model": str(pack), "alias": "alpha"}],
            })
            h.tick()
            # While busy, neither more_samplers nor tfs has flipped yet.
            self.assertFalse(svc.more_samplers)
            self.assertNotIn("tfs", svc.sampling_defaults)

            h.router.leave(turn)
            h.reloader.poll_once()

        self.assertTrue(svc.more_samplers)
        self.assertEqual(svc.sampling_defaults.get("tfs"), 0.9)
        self.assertIn("--more-samplers", eng.spawn[1])

    def test_vision_sidecar_restarts_with_model_on_kind2_change(self):
        pack = self.tmp / "a.basalt"
        pack.write_bytes(b"a")
        eng = _FakeProcessEngine(["--model", str(pack)], loaded=True)
        old_vis = _FakeVision("old")
        new_vis = _FakeVision("new")
        new_vis._alive = False   # sidecar built with start=False, started by ServiceLoad._ensure_loaded
        h = _Harness(
            self.tmp,
            {"version": 2, "models": [{"model": str(pack), "alias": "alpha", "vision": "cpu"}]},
            cli_extra=["--engine-bin", "fake-basalt"], engines={"alpha": eng}, use_mock_engine=False,
        )
        svc = h.services[0]
        svc.vision = old_vis
        h.reloader._verified["alpha"] = (h.reloader._verified["alpha"][0], h.reloader._verified["alpha"][1], [old_vis])

        p1, p2, p3, p4 = self._patch_non_mock_reload()
        with p1, p2, p3, p4, mock.patch("serve.config_reload.make_vision", return_value=new_vis):
            h.write({"version": 2, "models": [{"model": str(pack), "alias": "alpha", "vision": "0"}]})
            h.tick()

        self.assertIs(svc.vision, new_vis)
        self.assertEqual(old_vis.unloaded, 1)
        self.assertEqual(old_vis.closed, 1)
        self.assertEqual(new_vis.restarted, 1)
        self.assertEqual(svc.vision_card, 0)
        self.assertIsNone(h.reloader.pending_config())

    def test_pool_partial_replica_failure_rolls_back_all_replicas_and_deferred_live(self):
        pack = self.tmp / "a.basalt"
        pack.write_bytes(b"a")
        eng0 = _FakeProcessEngine(["--model", str(pack), "--gpu", "0"], loaded=True)
        eng1 = _FakeProcessEngine(
            ["--model", str(pack), "--gpu", "0"], loaded=True,
            fail_if=lambda args: "--more-samplers" in args,
        )
        h = _Harness(
            self.tmp,
            {"version": 2, "models": [{"model": str(pack), "alias": "alpha"}]},
            cli_extra=["--engine-bin", "fake-basalt"], engines={"alpha": eng0}, use_mock_engine=False,
        )
        svc0 = h.services[0]
        svc1 = Service(eng1, svc0.tok, svc0.template, model_name="alpha", grammar_engine=True)
        svc1.gpu_indices, svc1.gpu_index, svc1.vision_card, svc1.kv_formats, svc1.card = [1], 1, None, None, {"gpus": 1}
        v0, v1 = _FakeVision("v0"), _FakeVision("v1")
        svc0.vision, svc1.vision = v0, v1
        h.router.pools[svc0] = [svc0, svc1]
        h.router.primary[svc0] = svc0
        h.router.primary[svc1] = svc0
        h.router.engines = [svc0, svc1]
        h.router.active[svc0] = None
        cur_m = h.reloader._current.models[0]
        cur_m.replica_count = 2
        cur_m.replicas = [cur_m.replicas[0], cur_m.replicas[0]]
        h.reloader._verified["alpha"] = (cur_m.engine_fingerprint, list(cur_m.replicas), [v0, v1])

        def fake_pool_plan(a, file_eng, cli_eng):
            return [
                {"devices": "0", "cards": [{"smi": 0, "visible": 0}], "kv": ["fp16", "int8"], "spec": 8},
                {"devices": "1", "cards": [{"smi": 1, "visible": 1}], "kv": ["fp16", "int8"], "spec": 8},
            ]

        def fake_pool_check(a, file_eng, cli_eng, used, known, plan):
            return {
                "model_name": "alpha", "args": ["--model", str(pack), *file_eng, *cli_eng],
                "gpu": "0", "gpu_smi": [0], "kv": ["fp16", "int8"], "items": [], "start_lines": [],
                "log": str(self.tmp / "eng.log"), "pool_plans": plan,
            }

        with (
            mock.patch("serve.server.plan_of", side_effect=fake_pool_plan),
            mock.patch("serve.server.check_model", side_effect=fake_pool_check),
            mock.patch("serve.config_reload.model_file_problems", return_value=[]),
            mock.patch("serve.config_reload.check_start", return_value=None),
        ):
            h.write({
                "version": 2,
                "server": {"more-samplers": "on", "tfs": 0.9},
                "models": [{"model": str(pack), "alias": "alpha"}],
            })
            h.tick()

        # Replica 0 succeeded then replica 1 failed -> both rolled back to old spawn, visions and deferred sampling.
        self.assertTrue(eng0.alive())
        self.assertTrue(eng1.alive())
        self.assertNotIn("--more-samplers", eng0.spawn[1])
        self.assertNotIn("--more-samplers", eng1.spawn[1])
        self.assertIs(svc0.vision, v0)
        self.assertIs(svc1.vision, v1)
        self.assertEqual(v0.closed, 0)
        self.assertEqual(v1.closed, 0)
        self.assertNotIn("tfs", svc0.sampling_defaults)
        self.assertNotIn("tfs", svc1.sampling_defaults)
        self.assertIn("simulated OOM", h.reloader.pending_config()["error"])

    def test_missing_file_pauses_a_queued_reload_until_the_edit_is_confirmed(self):
        pack = self.tmp / "a.basalt"
        pack.write_bytes(b"a")
        eng = _FakeProcessEngine(["--model", str(pack), "--max-context", "8192"], loaded=True)
        original = {"version": 2, "models": [{"model": str(pack), "alias": "alpha", "max-context": 8192}]}
        h = _Harness(self.tmp, original, cli_extra=["--engine-bin", "fake-basalt"],
                     engines={"alpha": eng}, use_mock_engine=False)
        turn = h.router.join(h.services[0], generation=True)
        h.router.wait(turn, 5.0)
        p1, p2, p3, p4 = self._patch_non_mock_reload()
        with p1, p2, p3, p4:
            h.write({"version": 2, "models": [{"model": str(pack), "alias": "alpha", "max-context": 65536}]})
            h.tick()
            self.assertEqual(h.reloader.pending_config()["waiting_models"], ["alpha"])
            h.path.unlink()
            h.router.leave(turn)
            h.reloader.poll_once()
            self.assertEqual(eng.unloads, 0)
            h.write("{ invalid json")
            h.tick()
            self.assertIn("not valid JSON", h.reloader.pending_config()["error"])
            self.assertEqual(eng.unloads, 0)
            h.write(original)
            h.tick()
            self.assertIsNone(h.reloader.pending_config())
            self.assertEqual(eng.unloads, 0)
            self.assertEqual(eng.restarts, [])

    def test_debouncing_revert_pauses_queued_kind2_reload_without_unloading(self):
        pack = self.tmp / "a.basalt"
        pack.write_bytes(b"a")
        eng = _FakeProcessEngine(["--model", str(pack), "--max-context", "8192"], loaded=True)
        h = _Harness(
            self.tmp,
            {"version": 2, "models": [{"model": str(pack), "alias": "alpha", "max-context": 8192}]},
            cli_extra=["--engine-bin", "fake-basalt"], engines={"alpha": eng}, use_mock_engine=False, debounce_s=0.1,
        )
        svc = h.services[0]
        turn = h.router.join(svc, generation=True)
        h.router.wait(turn, 5.0)
        p1, p2, p3, p4 = self._patch_non_mock_reload()
        with p1, p2, p3, p4:
            # Queue Kind-2 change B while busy.
            h.write({"version": 2, "models": [{"model": str(pack), "alias": "alpha", "max-context": 65536}]})
            h.reloader.poll_once()
            time.sleep(0.12)
            h.reloader.poll_once()
            self.assertEqual(h.reloader.pending_config()["waiting_models"], ["alpha"])

            # Revert file back to A and become idle; poll during debounce must NOT execute stale B.
            h.write({"version": 2, "models": [{"model": str(pack), "alias": "alpha", "max-context": 8192}]})
            h.router.leave(turn)
            h.reloader.poll_once()   # sees revert A, starts debounce -> skips draining stale B
            self.assertEqual(eng.unloads, 0)
            self.assertEqual(eng.restarts, [])

            # After debounce confirms A, waiting queue clears with zero reloads.
            time.sleep(0.12)
            h.reloader.poll_once()
            self.assertEqual(eng.unloads, 0)
            self.assertIsNone(h.reloader.pending_config())

    def test_failed_kind2_rollback_preserves_already_applied_gbnf_grammar(self):
        pack = self.tmp / "a.basalt"
        pack.write_bytes(b"a")
        eng = _FakeProcessEngine(
            ["--model", str(pack), "--max-context", "8192"], loaded=True,
            fail_if=lambda args: "999999" in args,
        )
        h = _Harness(
            self.tmp,
            {"version": 2, "server": {"gbnf-grammar": "off"},
             "models": [{"model": str(pack), "alias": "alpha", "max-context": 8192}]},
            cli_extra=["--engine-bin", "fake-basalt"], engines={"alpha": eng}, use_mock_engine=False,
        )
        svc = h.services[0]
        self.assertFalse(svc.gbnf_grammar)
        p1, p2, p3, p4 = self._patch_non_mock_reload()
        with p1, p2, p3, p4:
            # Simultaneously turn gbnf-grammar on (Kind 1) and apply a failing Kind-2 max-context.
            h.write({
                "version": 2, "server": {"gbnf-grammar": "on"},
                "models": [{"model": str(pack), "alias": "alpha", "max-context": 999999}],
            })
            h.tick()
        # Kind-2 rolled back to 8192, but Kind-1 gbnf_grammar stays True in sync with the snapshot.
        self.assertTrue(svc.gbnf_grammar)
        self.assertIn("8192", eng.spawn[1])
        self.assertIn("simulated OOM", h.reloader.pending_config()["error"])

    def test_adapter_entry_change_waits_for_restart_without_restarting_engine(self):
        pack, ada = self.tmp / "a.basalt", self.tmp / "a.gguf"
        pack.write_bytes(b"a")
        ada.write_bytes(b"b")
        base = {"model": str(pack), "alias": "base", "temperature": 0.7}
        steered = {"base": "base", "alias": "steered", "adapter": str(ada), "temperature": 0.2}
        eng = _FakeProcessEngine(["--model", str(pack), "--adapter", f"{ada},name=steered"], loaded=True)
        h = _Harness(self.tmp, {"version": 2, "models": [base, steered]},
                     cli_extra=["--engine-bin", "fake-basalt"], engines={"base": eng}, use_mock_engine=False)
        p1, p2, p3, p4 = self._patch_non_mock_reload()
        with p1, p2, p3, p4:
            # Removing the adapter entry reports restart_required, keeps the engine running, and still applies live edits.
            h.write({"version": 2, "models": [{**base, "temperature": 0.5}]})
            h.tick()
            self.assertEqual(eng.unloads, 0)
            self.assertEqual(eng.restarts, [])
            self.assertTrue(any("name=steered" in w for w in eng.spawn[1]))
            self.assertEqual(h.services[0].sampling_defaults["temperature"], 0.5)
            self.assertIn("models", h.reloader.pending_config()["restart_fields"])
            # Renaming alongside more-samplers + tfs keeps the engine untouched, applies independent live edits, and doesn't leak tfs.
            h.write({"version": 2, "server": {"more-samplers": "on", "tfs": 0.9},
                     "models": [{**base, "temperature": 0.5, "idle-unload": 120}, {**steered, "alias": "other"}]})
            h.tick()
            self.assertEqual((eng.unloads, eng.restarts), (0, []))
            self.assertEqual(h.services[0].idle_unload_s, 120)
            self.assertNotIn("tfs", h.services[0].sampling_defaults)
            self.assertNotIn("tfs", h.reloader._current.models[0].live.sampling_defaults)
            self.assertIn("models", h.reloader.pending_config()["restart_fields"])
            # Reverting clears restart_required and reverts idle-unload (proving live snapshot stayed in sync) with zero restarts.
            h.write({"version": 2, "models": [{**base, "temperature": 0.5}, steered]})
            h.tick()
            self.assertEqual((eng.unloads, h.services[0].idle_unload_s), (0, 0))
            self.assertIsNone(h.reloader.pending_config())
            h.services[0].stop()


class TestKind3AndReporting(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_kind3_reports_restart_required_in_metrics_prometheus_and_ui_state(self):
        h = _Harness(
            self.tmp,
            {"version": 2, "server": {"port": 8080},
             "models": [{"model": "a.basalt", "alias": "alpha", "temperature": 0.6}]},
        )
        svc = h.services[0]
        # Mixed change: Kind 1 (temperature) applies live; Kind 3 (port + added model) reports restart required.
        h.write({
            "version": 2,
            "server": {"port": 9090},
            "models": [
                {"model": "a.basalt", "alias": "alpha", "temperature": 0.3},
                {"model": "b.basalt", "alias": "beta"},
            ],
        })
        h.tick()
        self.assertEqual(svc.sampling_defaults["temperature"], 0.3)
        m = h.router.metrics(svc)
        pc = m["pending_config"]
        self.assertTrue(pc["restart_required"])
        self.assertIn("port", pc["restart_fields"])
        self.assertIn("models", pc["restart_fields"])
        self.assertTrue(h.shared.config_text.pending())
        self.assertTrue(h.shared.config_text.read(None, True)["restart"])

        prom = render_prometheus([(m, h.router.prom_snapshot(svc))])
        self.assertIn('basalt_config_reload_pending{reason="restart"} 1', prom)
        self.assertIn('basalt_config_reload_pending{reason="waiting"} 0', prom)
        self.assertIn('basalt_config_reload_pending{reason="error"} 0', prom)

        # UIState key changes when reloader state changes.
        ui = UIState(h.router)
        k1 = ui._key()

        # Reverting Kind 3 changes clears restart_required and pending_config.
        h.write({
            "version": 2,
            "server": {"port": 8080},
            "models": [{"model": "a.basalt", "alias": "alpha", "temperature": 0.3}],
        })
        h.tick()
        k2 = ui._key()
        self.assertNotEqual(k1, k2)
        self.assertNotIn("pending_config", h.router.metrics(svc))
        self.assertFalse(h.shared.config_text.pending())

    def test_classify_changes_detects_model_rename_and_path_swap(self):
        h = _Harness(self.tmp, {"version": 2, "models": [{"model": "a.basalt", "alias": "alpha"}]})
        cur = h.reloader._current
        _, cand = h.reloader._validate_and_parse(json.dumps({
            "version": 2, "models": [{"model": "a.basalt", "alias": "renamed"}]
        }))
        diff = classify_changes(cur, cand)
        self.assertIn("models", diff.restart_fields)
        self.assertEqual(diff.live_models, {})
        self.assertEqual(diff.engine_models, {})


if __name__ == "__main__":
    unittest.main()
