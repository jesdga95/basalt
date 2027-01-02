"""Several models behind one server: what the start checks of each entry, and the names two entries may share."""
from __future__ import annotations

import json
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.service import Service
from serve.util.text import ByteTokenizer

TEMPLATE = Path(__file__).resolve().parents[1] / "chat_template.jinja"


class Startup(unittest.TestCase):
    """main() over a config of two models: what each entry's checks do, with no engine and no weights."""

    def run_main(self, cfg, plan=None, refused=None, argv=(), listen=None, lazy=True):
        """main() to the end of the registration: (exit code, stderr, the plan calls, the registry). The server's own
        HTTP listener is a stand-in; the loop ends once every model has been checked."""
        import io
        import sys
        import tempfile
        from serve import server
        err, made = io.StringIO(), []

        class Spy(server.Registry):
            def __init__(self, *a):
                super().__init__(*a)
                made.append(self)
        real_sleep = time.sleep
        real_thread = threading.Thread
        checks = []                                     # the thread that runs the start's model checks

        def thread(*a, **k):
            t = real_thread(*a, **k)
            if k.get("name") == "register":
                checks.append(t)
            return t

        def sleep(seconds):
            if threading.current_thread() is not threading.main_thread():
                return real_sleep(seconds)               # the helper threads' own waits
            if made[0].done:
                # the checks are over: join the thread that ran them, so nothing it records is still in flight.  A start
                # that failed (`fatal`) is then left to main()'s own loop, which returns 2 for it - interrupting here
                # would race it and hand back 0 (issue #1252).
                if checks:
                    checks[0].join(30)
                    if made[0].fatal is not None:
                        return
                raise KeyboardInterrupt
            real_sleep(0.01)
        with tempfile.TemporaryDirectory() as d:
            eng = Path(d) / "eng"
            eng.write_bytes(b"")
            conf = Path(d) / "c.json"
            conf.write_text(json.dumps(cfg))
            for entry in cfg.get("models", []):                  # the launch check wants every model file to exist
                (Path(d) / entry["model"]).write_bytes(b"")
            # port 0: the start's port probe never meets a server already running on the box
            args = ["server", "--config", str(conf), "--engine-bin", str(eng), "--port", "0", *argv]
            if lazy:
                args.append("--lazy")
            tok = {"vocab.json": b"{}", "merges.txt": b"", "token_type.json": b"[]"}
            # Later converter tests fork pool workers that must not inherit the server's SIGTERM handler.
            with mock.patch.object(sys, "argv", args), mock.patch.object(sys, "stderr", err), mock.patch.object(sys, "stdout", sys.stdout), \
                    mock.patch.object(server, "signal"), \
                    mock.patch("serve.engine.modelfile.model_config", side_effect=lambda spec, binary: {
                        "args": [], "engine_bin": str(eng), "log": None, "tokenizer": tok, "model_name": spec.alias or Path(spec.path).name}), \
                    mock.patch("serve.start_models.model_plan", side_effect=plan or (lambda *a: {"devices": "0", "cards": [{"smi": 0}]})) as p, \
                    mock.patch.object(server, "flag_refused", side_effect=refused or (lambda *a: False)), \
                    mock.patch.object(server, "engine_flags_of", return_value={"--kv", "--max-context", "--spec", "--pool-workers"}), \
                    mock.patch.object(server, "Registry", Spy), mock.patch.object(server.threading, "Thread", thread), \
                    mock.patch.object(server.time, "sleep", sleep), \
                    mock.patch.object(server, "serve", side_effect=listen or (lambda *a, **k: mock.MagicMock())):
                try:
                    code = server.main()
                except SystemExit as e:
                    code = e.code
        return code, err.getvalue(), p.call_args_list, made[0] if made else None

    def test_register_launch_failure_closes_both_listeners(self):
        self.check_listener_rollback("register")

    def test_ready_announcement_failure_closes_both_listeners(self):
        self.check_listener_rollback("ready")

    def check_listener_rollback(self, failure):
        from serve.server import serve, tagged
        from serve.handler_server import Server
        listeners, threads = [], []

        def announce(tag, *args, **kwargs):
            if failure == "ready" and tag == "ready":
                raise RuntimeError("ready refused")
            return tagged(tag, *args, **kwargs)

        real_start = threading.Thread.start

        def start(thread):
            if isinstance(getattr(thread._target, "__self__", None), Server):
                threads.append(thread)
            if failure == "register" and thread.name == "register":
                raise RuntimeError("register refused")
            return real_start(thread)

        def listen(router, **kw):
            httpd = serve(router, port=0, web_port=0)
            listeners.append(httpd)
            return httpd

        try:
            with (mock.patch.object(threading.Thread, "start", start),
                  mock.patch("serve.server.tagged", announce),
                  self.assertRaisesRegex(RuntimeError, failure + " refused")):
                self.run_main({"models": [{"model": "a.basalt"}]}, listen=listen)
            httpd, = listeners
            self.assertTrue(httpd.router.stopping)
            self.assertEqual(len(threads), 2)
            for thread in threads:
                thread.join(2)
                self.assertFalse(thread.is_alive())
            for listener in (httpd, httpd.web):
                self.assertTrue(listener.log_stop.is_set())
                self.assertEqual(listener.fileno(), -1)
        finally:
            for httpd in listeners:
                if httpd.fileno() != -1:
                    httpd.shutdown()
                    httpd.server_close()

    def test_stop_before_registration_leaves_cleanup_with_builder(self):
        from serve.router import Router
        add = Router.add_service
        built = []

        def stop_first(router, svc, index, pool, adapted):
            for replica in pool:
                replica.engine.close = mock.Mock()
                replica.vision = mock.Mock()
                built.append((router, replica))
            router.stop()
            accepted = add(router, svc, index, pool, adapted)
            router.registry.finish()
            return accepted

        with (mock.patch.object(Router, "add_service", stop_first),
              mock.patch("serve.server.replica_configs", side_effect=lambda cfg: [dict(cfg), dict(cfg)]),
              mock.patch.object(Service, "start_idle_unload") as unload,
              mock.patch.object(Service, "start_idle_sleep") as sleep):
            code, err, _, registry = self.run_main({"models": [{"model": "a.basalt"}]}, lazy=False)
        self.assertEqual(code, 0, err)
        self.assertEqual(len(built), 2)
        self.assertIsNone(registry.slots[0].svc)
        for router, svc in built:
            self.assertEqual(router.engines, [])
            self.assertTrue(svc.stopping.is_set())
            svc.engine.close.assert_called_once_with()
            svc.vision.close.assert_called_once_with()
            router.preload(svc)
            self.assertFalse(router.queue)
            self.assertIsNone(router.worker)
        unload.assert_not_called()
        sleep.assert_not_called()

    def test_shutdown_stops_the_service_first(self):
        stopped_at_close = []

        def listen(router, **kw):
            finish = router.registry.finish

            def registered():
                for svc in router.engines:
                    svc.engine.close = lambda s=svc: stopped_at_close.append((router.stopping, s.stopping.is_set()))
                finish()

            router.registry.finish = registered
            return mock.MagicMock()

        code, err, _, _ = self.run_main({"models": [{"model": "a.basalt"}, {"model": "b.basalt"}]}, listen=listen)
        self.assertEqual(code, 0, err)
        self.assertEqual(stopped_at_close, [(True, True), (True, True)])

    def test_stop_after_registration_closes_model_without_boot_load(self):
        def listen(router, **kw):
            finish = router.registry.finish

            def stop_at_finish():
                router.engines[0].engine.close = mock.Mock()
                router.stop()
                finish()

            router.registry.finish = stop_at_finish
            return mock.MagicMock()

        with mock.patch.object(Service, "start_load") as load:
            code, err, _, registry = self.run_main({"models": [{"model": "a.basalt"}]}, listen=listen, lazy=False)
        self.assertEqual(code, 0, err)
        svc = registry.slots[0].svc
        svc.engine.close.assert_called_once_with()
        load.assert_not_called()
        with mock.patch.object(threading.Thread, "start") as start:
            svc.start_load()
            start.assert_not_called()
        self.assertFalse(svc.loading)

    def test_stop_interrupts_idle_sleep(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate.from_file(TEMPLATE))
        svc.idle_sleep_s = 120
        svc.engine.can_sleep = lambda: True
        svc.engine.sleep = mock.Mock()
        started = []
        start = threading.Thread.start

        def capture(thread):
            start(thread)
            started.append(thread)

        with mock.patch.object(threading.Thread, "start", capture):
            svc.start_idle_sleep(announce=False)
        worker, = started
        svc.stop()
        worker.join(2)
        self.assertFalse(worker.is_alive())

    def test_refused_boot_worker_clears_loading(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate.from_file(TEMPLATE))
        with mock.patch.object(threading.Thread, "start", side_effect=RuntimeError("no worker")):
            with self.assertRaisesRegex(RuntimeError, "no worker"):
                svc.start_load()
        self.assertFalse(svc.loading)

    def test_open_is_armed_even_if_the_engine_finishes_before_start_load_returns(self):
        events = []

        def fast_load(svc):
            events.append("load")
            svc.on_loaded()
            events.append("return")

        with mock.patch.object(Service, "start_load", fast_load), \
                mock.patch("webbrowser.open", side_effect=lambda url: events.append("open")):
            code, err, _, _ = self.run_main({"models": [{"model": "a.basalt"}]}, argv=("--open",), lazy=False)
        self.assertEqual(code, 0, err)
        self.assertEqual(events, ["load", "open", "return"])

    def test_every_entry_is_checked_with_its_own_words(self):
        code, _, calls, _ = self.run_main({"engine": {"pool-workers": 8},
                                        "models": [{"model": "a.basalt", "gpu": "all", "gpu-mode": "peer", "kv": "int8", "max-context": 262144},
                                                   {"model": "b.basalt", "gpu": "0,1", "gpu-mode": "split", "gpu-share": "3,1", "max-context": 1048576}]})
        self.assertEqual(code, 0)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0].args[2], "all")
        self.assertEqual(calls[0].args[4:], ("peer", None))                      # the mode and the shares go with the cards
        self.assertEqual((calls[1].args[2], calls[1].args[4:]), ("0,1", ("split", "3,1")))
        self.assertEqual(calls[0].args[3], ["--pool-workers", "8", "--kv", "int8", "--max-context", "262144"])
        self.assertEqual(calls[1].args[3], ["--pool-workers", "8", "--max-context", "1048576"])

    def test_a_flag_an_entry_refuses_leaves_that_model_out_and_the_others_serve(self):
        def plan(engine_bin, path, gpu, words, mode=None, share=None):
            if path.endswith("b.basalt"):
                raise ValueError("unknown argument: --spec")
            return {"devices": "0", "cards": []}
        code, err, _, reg = self.run_main({"models": [{"model": "a.basalt", "spec": 7}, {"model": "b.basalt", "spec": 7}]}, plan)
        self.assertEqual(code, 0)
        self.assertIn("b.basalt: unknown argument: --spec", err)
        self.assertEqual([s.state for s in reg.slots], ["ready", "failed"])
        self.assertIn("unknown argument: --spec", reg.slots[1].error)

    def test_a_name_that_cannot_name_a_totals_file_leaves_only_that_model_out(self):
        names = ["Qwen4", "千问", "智谱", "\U0001f642", "千 问"]
        code, err, _, reg = self.run_main({"models": [{"model": f"{i}.basalt", "alias": n} for i, n in enumerate(names)]})
        self.assertEqual(code, 0, err)
        self.assertEqual([s.state for s in reg.slots], ["ready", "ready", "ready", "failed", "failed"])
        self.assertEqual([Path(s.svc.totals_path).name for s in reg.slots[:3]],
                         ["c.totals.qwen4.json", "c.totals.千问.json", "c.totals.智谱.json"])
        self.assertIn("no letters or digits", reg.slots[3].error)
        self.assertIn("would share the totals file", reg.slots[4].error)

    def test_the_kv_formats_in_the_engines_plan_reach_the_models_row(self):
        kv = {"supported": ["fp16", "int8", "k8v5"], "default": "fp16", "experimental": ["k8v5"]}

        def plan(engine_bin, path, gpu, words, mode=None, share=None):
            return {"devices": "0", "cards": [], **({"kv": kv} if path.endswith("a.basalt") else {})}
        code, _, _, reg = self.run_main({"models": [{"model": "a.basalt"}, {"model": "b.basalt"}]}, plan)
        self.assertEqual(code, 0)
        self.assertEqual(reg.slots[0].svc.model_entry()["kv"], kv)
        self.assertNotIn("kv", reg.slots[1].svc.model_entry())      # a model that takes no --kv: the plan names none

    def test_every_model_failing_stops_the_start(self):
        def plan(engine_bin, path, gpu, words, mode=None, share=None):
            raise ValueError("unknown argument: --spec")
        code, err, _, reg = self.run_main({"models": [{"model": "a.basalt", "spec": 7}, {"model": "b.basalt", "spec": 7}]}, plan)
        self.assertEqual(code, 2)
        self.assertRegex(err, "no model passed its checks: .*a.basalt: unknown argument: --spec")

    def test_removed_kv_in_final_error(self):
        def plan(*args, **kwargs):
            raise ValueError("bad format")
        code, err, _, _ = self.run_main({"models": [{"model": "a.basalt", "kv": "q4_0"}]}, plan)
        self.assertEqual(code, 2)
        self.assertIn("requested --kv q4_0", err.split("no model passed its checks")[-1])
        from serve.config import slots_text
        self.assertIn("requested --max-running 2", slots_text(1, 786432, "full", 2))

    def test_a_kv_the_entry_cannot_take_fails_it_and_a_top_level_one_is_skipped(self):
        def plan(engine_bin, path, gpu, words, mode=None, share=None):
            if path.endswith("b.basalt") and "--kv" in words:
                raise ValueError("unknown argument: --kv")
            return {"devices": "0", "cards": []}
        code, err, _, reg = self.run_main({"models": [{"model": "a.basalt", "kv": "int8"}, {"model": "b.basalt", "kv": "int8"}]}, plan)
        self.assertEqual(code, 0)
        self.assertIn("b.basalt: unknown argument: --kv", err)
        code, _, calls, _ = self.run_main({"engine": {"kv": "int8"}, "models": [{"model": "a.basalt"}, {"model": "b.basalt"}]}, plan,
                                       refused=lambda bin_, path, group: path.endswith("b.basalt") and group[0] == "--kv")
        self.assertEqual(code, 0)
        self.assertEqual(calls[0].args[3], ["--kv", "int8"])
        self.assertEqual(calls[1].args[3], [])

    def test_a_context_past_the_maximum_stops_the_start(self):
        def plan(engine_bin, path, gpu, words, mode=None, share=None):
            raise ValueError("--max-context 2097152 is past the model's maximum context of 1048576 tokens")
        code, err, _, reg = self.run_main({"models": [{"model": "b.basalt", "max-context": 2097152}]}, plan)
        self.assertEqual(code, 2)
        self.assertIn("past the model's maximum", err)

    def test_a_top_level_flag_a_model_refuses_is_left_out(self):
        code, _, calls, _ = self.run_main({"engine": {"spec": 7},
                                        "models": [{"model": "a.basalt"}, {"model": "b.basalt"}]},
                                       refused=lambda bin_, path, group: path.endswith("b.basalt") and group[0] == "--spec")
        self.assertEqual(code, 0)
        self.assertEqual(calls[0].args[3], ["--spec", "7"])
        self.assertEqual(calls[1].args[3], [])

    def test_a_flag_no_model_has_stops_the_start(self):
        code, err, _, reg = self.run_main({"engine": {"spc": 7}, "models": [{"model": "a.basalt"}]})
        self.assertEqual(code, 2)
        self.assertIn("--spc is not an engine flag", err)

    def test_the_models_are_checked_after_the_server_listens(self):
        order = []

        def plan(*a):
            order.append("plan")
            return {"devices": "0", "cards": []}

        def listen(*a, **k):
            order.append("listen")
            return mock.MagicMock()
        code, _, _, _ = self.run_main({"models": [{"model": "a.basalt"}]}, plan, listen=listen)
        self.assertEqual(order, ["listen", "plan"])


class Names(unittest.TestCase):
    def service(self, tok, name, args=(), path=None):
        engine = MockEngine(tok, "x")
        engine.spawn = (None, list(args))
        if path is not None:
            engine.model_path = path
        return Service(engine, tok, ChatTemplate.from_file(TEMPLATE), model_name=name)

    def test_two_entries_cannot_share_a_name_or_a_conversation_folder(self):
        import io
        from serve import server
        tok = ByteTokenizer()
        with self.assertRaisesRegex(server.ModelError, "names two models"):
            server.check_models([self.service(tok, "A"), self.service(tok, "A")])
        shared = ["--conversation-cache-disk-mib", "100", "--conversation-cache-dir", "/x"]
        with self.assertRaisesRegex(server.ModelError, "share the conversation folder"):
            server.check_models([self.service(tok, "A", shared), self.service(tok, "B", shared)])
        server.check_models([self.service(tok, "A", shared), self.service(tok, "B")])

    def test_two_aliases_may_share_one_model_file(self):
        # docs/configuration/models.md: the file's name is a request route, not an identity; two profiles of one
        # file each carry their own alias, so check_models must accept them and only refuse duplicate aliases.
        import io
        from serve import server
        tok = ByteTokenizer()
        one = "models/Qwen3.8-27B.basalt"
        server.check_models([self.service(tok, "qwen3.8-27b", path=one),
                             self.service(tok, "qwen3.8-27b-vision", path=one)])
        with self.assertRaisesRegex(server.ModelError, "names two models"):
            server.check_models([self.service(tok, "same", path=one), self.service(tok, "same", path=one)])


if __name__ == "__main__":
    unittest.main()
