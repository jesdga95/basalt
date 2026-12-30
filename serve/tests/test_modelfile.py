"""--model FILE.basalt: the config derived from the file, the tokenizer read in memory, the peer card, vision."""
import errno
import io
import json
import sys
import threading
import time
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from serve.engine import modelfile
from serve.server import engine_args, gpus_in_play
from model_file import ModelFile, ModelWriter  # noqa: E402

META = {"name": "tiny-basalt",
        "gguf_kv": {"general.sampling.temp": 0.699999988079071, "general.sampling.top_p": 0.8999999761581421,
                    "general.sampling.top_k": 20, "general.sampling.xtc_threshold": 0.1}}
SAMPLING = {"temperature": 0.7, "top_p": 0.9, "top_k": 20}
TOKENIZER = {"vocab.json": b'{"a": 0}', "merges.txt": b"a a", "token_type.json": b"[1]",
             "chat_template.jinja": b"{{ messages }}"}


class Tmp(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.dir = Path(self.td.name)
        patch = mock.patch.object(modelfile, "cache_root", lambda: self.dir / "cache")
        patch.start()
        self.addCleanup(patch.stop)
        self.engine_bin = self.dir / "bin" / "basalt"
        self.engine_bin.parent.mkdir()
        self.engine_bin.write_text("")

    def build(self, vision=False, meta=META, audio=False):
        path = self.dir / "tiny.basalt"
        w = ModelWriter(str(path))
        w.add_bytes("meta", json.dumps(meta).encode())
        for n, b in TOKENIZER.items():
            w.add_bytes("tokenizer/" + n, b)
        if vision:
            w.add_bytes("vision/mmproj", b"MMPROJ" * 100)
            w.add_bytes("vision/text_vocab", b"VOCAB")
        if audio:
            w.add_bytes("audio/mmproj", b"loaded on first clip")
        w.close()
        return str(path)


class Derivation(Tmp):
    def test_embedded_audio_is_independent_of_vision(self):
        for arch in ("qwen4exp", "mistral5", "museglimmer"):
            with self.subTest(arch=arch):
                path = self.build(vision=True, audio=True, meta={"gguf_kv": {"general.architecture": arch}})
                cfg = modelfile.model_config(modelfile.ModelSpec(path), str(self.engine_bin))
                self.assertEqual(cfg["arch"], arch)
                self.assertEqual(cfg["audio"], path)
                self.assertNotIn("vision", cfg)

    def test_incompatible_audio_is_not_advertised(self):
        for meta in ({"arch": "other"}, {"arch": "mistral5", "gguf_kv": {"general.architecture": "qwen4exp"}}):
            with self.subTest(meta=meta), self.assertRaisesRegex(ValueError, "incompatible architecture"):
                path = self.build(audio=True, meta=meta)
                modelfile.model_config(modelfile.ModelSpec(path), str(self.engine_bin))

    def test_a_qwen4_tokenizer_without_the_protocol_key_is_qwen4s_chat(self):
        """A Qwen4 pack converted before the protocol key existed renders with Qwen4's encoder, not the bundled Qwen3.5
        template, whose thinking-off prompt lets the model write its reasoning into the answer."""
        from serve.models import dialect_for
        from serve.models.qwen4 import QWEN4_PROTOCOL, Qwen4
        for pre, protocol in (("qwen4", QWEN4_PROTOCOL), ("qwen35", None)):
            with self.subTest(pre):
                kv = {"general.architecture": "qwen4exp", "tokenizer.ggml.pre": pre}
                cfg = modelfile.model_config(modelfile.ModelSpec(self.build(meta={"gguf_kv": kv})), str(self.engine_bin))
                self.assertEqual(cfg["chat_protocol"], protocol)
                self.assertEqual(isinstance(dialect_for(cfg["arch"], None, cfg["chat_protocol"]), Qwen4), bool(protocol))

    def test_config(self):
        path = self.build()
        cfg = modelfile.model_config(modelfile.ModelSpec(path), str(self.engine_bin))
        self.assertEqual(cfg["engine_bin"], str(self.engine_bin))
        self.assertEqual(cfg["args"], ["--model", path])
        self.assertEqual(cfg["model_name"], "tiny-basalt")
        self.assertEqual(cfg["sampling"], SAMPLING)
        self.assertTrue(cfg["log"].startswith(str(self.dir / "cache")))
        self.assertNotIn("vision", cfg)
        self.assertEqual(engine_args(cfg), cfg["args"])

    def test_cache_key_is_the_meta_hash(self):
        path = self.build()
        key = ModelFile(path).sections["meta"][2].hex()[:16]
        cfg = modelfile.model_config(modelfile.ModelSpec(path), str(self.engine_bin))
        self.assertEqual(Path(cfg["log"]), self.dir / "cache" / key / "engine.log")

    def test_inaccessible_cache_error_names_the_log_and_how_to_fix_it(self):
        path = self.build()
        cache = modelfile.cache_dir(ModelFile(path))
        spec = modelfile.ModelSpec(path)
        for exc in (PermissionError(errno.EACCES, "Permission denied"), PermissionError(errno.EPERM, "Operation not permitted"),
                    OSError(errno.EROFS, "Read-only file system")):
            with self.subTest(errno=exc.errno), mock.patch.object(Path, "mkdir", side_effect=exc):
                with self.assertRaises(type(exc)) as error:
                    modelfile.model_config(spec, str(self.engine_bin))
                self.assertEqual(error.exception.errno, exc.errno)
                self.assertEqual(error.exception.filename, str(cache))
                self.assertIs(error.exception.__cause__, exc)
                for text in (exc.strerror, "engine.log", "write access", "/data"):
                    self.assertIn(text, str(error.exception))

        full = OSError(errno.ENOSPC, "No space left on device")
        with mock.patch.object(Path, "mkdir", side_effect=full), self.assertRaises(OSError) as error:
            modelfile.model_config(spec, str(self.engine_bin))
        self.assertIs(error.exception, full)

    def test_conversation_dir_follows_the_budget(self):
        path = self.build()
        key = ModelFile(path).sections["meta"][2].hex()[:16]
        conv = str(self.dir / "cache" / key / "conversations")

        def args(*words):
            return modelfile.model_config(modelfile.ModelSpec(path, engine_words=tuple(words)), str(self.engine_bin))["args"]
        self.assertEqual(args(), ["--model", path])
        self.assertEqual(args("--conversation-cache-disk-mib", "0"), ["--model", path, "--conversation-cache-disk-mib", "0"])
        self.assertEqual(args("--conversation-cache-dir", "/x"), ["--model", path, "--conversation-cache-dir", "/x"])
        self.assertEqual(args("--conversation-cache-disk-mib", "32768"),
                         ["--model", path, "--conversation-cache-disk-mib", "32768", "--conversation-cache-dir", conv])
        self.assertEqual(args("--conversation-cache-disk-mib", "5", "--conversation-cache-dir", "/x"),
                         ["--model", path, "--conversation-cache-disk-mib", "5", "--conversation-cache-dir", "/x"])

    def test_tokenizer_is_read_from_the_sections_and_nothing_is_written(self):
        path = self.build()
        cfg = modelfile.model_config(modelfile.ModelSpec(path), str(self.engine_bin))
        self.assertEqual(cfg["tokenizer"], TOKENIZER)
        self.assertEqual(list(Path(cfg["log"]).parent.iterdir()), [])

    def test_missing_tokenizer_and_bad_file(self):
        w = ModelWriter(str(self.dir / "bare.basalt"))
        w.add_bytes("meta", b"{}")
        w.close()
        with self.assertRaises(ValueError):
            modelfile.model_config(modelfile.ModelSpec(str(self.dir / "bare.basalt")), str(self.engine_bin))
        (self.dir / "junk").write_bytes(b"x" * 5000)
        with self.assertRaises(ValueError):
            modelfile.model_config(modelfile.ModelSpec(str(self.dir / "junk")), str(self.engine_bin))


class Peer(Tmp):
    def test_no_gpu_flag_is_added(self):
        # the engine picks each card's role from --gpu, which the server passes after resolving it
        path = self.build()
        cfg = modelfile.model_config(modelfile.ModelSpec(path), str(self.engine_bin))
        self.assertEqual(cfg["args"], ["--model", path])
        self.assertEqual(gpus_in_play(cfg, cfg["args"]), [0])

    def test_vision_tells_the_engine(self):
        path = self.build(vision=True)
        (self.engine_bin.parent / "basalt-vision").write_text("")
        cfg = modelfile.model_config(modelfile.ModelSpec(path, vision=True), str(self.engine_bin))
        self.assertIn("vision", cfg)
        self.assertIn("--vision-external", cfg["args"])     # the sidecar's embeddings; the engine encodes nothing
        self.assertNotIn("--vision", cfg["args"])

    def test_a_spec_alias_names_the_model(self):
        cfg = modelfile.model_config(modelfile.ModelSpec(self.build(), alias="mine"), str(self.engine_bin))
        self.assertEqual(cfg["model_name"], "mine")

    def test_engine_words_follow_the_model_as_given(self):
        path = self.build()
        args = modelfile.model_config(modelfile.ModelSpec(path, engine_words=tuple(["--spec", "0", "--mtp-max-t", "4", "--peer-exclusive"])), str(self.engine_bin))["args"]
        self.assertEqual(args, ["--model", path, "--spec", "0", "--mtp-max-t", "4", "--peer-exclusive"])

    def test_plain_pack_gives_only_the_model(self):
        path = self.build()
        self.assertEqual(modelfile.model_config(modelfile.ModelSpec(path), str(self.engine_bin))["args"], ["--model", path])

    def test_engine_args_in_an_old_pack_are_ignored(self):
        path = self.build(meta={**META, "engine_args": ["--spec", "7", "--kv", "int8"]})
        cfg = modelfile.model_config(modelfile.ModelSpec(path), str(self.engine_bin))
        self.assertEqual(cfg["args"], ["--model", path])
        self.assertEqual(cfg["sampling"], SAMPLING)


class Vision(Tmp):
    def test_sidecar_beside_the_engine_bin_opens_the_model_file(self):
        path = self.build(vision=True)
        side = self.engine_bin.parent / "basalt-vision"
        side.write_text("")
        v = modelfile.model_config(modelfile.ModelSpec(path, vision=True), str(self.engine_bin))["vision"]
        self.assertEqual(v["vision_bin"], str(side.resolve()))
        self.assertEqual(v["model"], path)                  # the sidecar reads vision/mmproj in place
        self.assertEqual(list((self.dir / "cache").glob("*/*")), [])

    def test_sidecar_takes_the_engine_bins_suffix(self):
        path = self.build(vision=True)
        exe = self.engine_bin.with_name("basalt.exe")
        exe.write_text("")
        side = self.engine_bin.parent / "basalt-vision.exe"
        side.write_text("")
        v = modelfile.model_config(modelfile.ModelSpec(path, vision="cpu"), str(exe))["vision"]
        self.assertEqual(v["vision_bin"], str(side.resolve()))

    def test_off_by_default(self):
        path = self.build(vision=True)
        (self.engine_bin.parent / "basalt-vision").write_text("")
        cfg = modelfile.model_config(modelfile.ModelSpec(path), str(self.engine_bin))
        self.assertNotIn("vision", cfg)
        self.assertNotIn("--vision", cfg["args"])
        self.assertNotIn("--vision-external", cfg["args"])

    def test_gpu_or_cpu_encoder(self):
        path = self.build(vision=True)
        (self.engine_bin.parent / "basalt-vision").write_text("")
        self.assertTrue(modelfile.model_config(modelfile.ModelSpec(path, vision="1"), str(self.engine_bin))["vision"]["gpu"])
        self.assertFalse(modelfile.model_config(modelfile.ModelSpec(path, vision="cpu"), str(self.engine_bin))["vision"]["gpu"])

    def test_modes_name_the_encoder(self):
        path = self.build(vision=True)
        (self.engine_bin.parent / "basalt-vision").write_text("")
        for mode, name in (("1", "1"), ("0", "0"), ("cpu", "cpu"), ("dynamic", "dynamic")):
            self.assertEqual(modelfile.model_config(modelfile.ModelSpec(path, vision=mode), str(self.engine_bin))["vision"]["mode"], name)

    def test_dynamic_has_the_engine_open_the_projector_and_needs_no_sidecar(self):
        path = self.build(vision=True)                      # no basalt-vision next to the engine
        cfg = modelfile.model_config(modelfile.ModelSpec(path, vision="dynamic"), str(self.engine_bin))
        self.assertEqual(cfg["vision"]["engine_bin"], cfg["engine_bin"])   # EngineVision gates its dir on the engine
        self.assertEqual(cfg["args"], ["--model", path, "--vision"])
        self.assertNotIn("--vision", modelfile.model_config(modelfile.ModelSpec(path), str(self.engine_bin))["args"])
        with self.assertRaisesRegex(ValueError, "basalt-vision"):
            modelfile.model_config(modelfile.ModelSpec(path, vision="1"), str(self.engine_bin))

    def test_in_engine_vision_names_the_engine_for_its_scratch_dir(self):
        path = self.build(vision=True)                      # a dialect whose encoder always lives in the engine
        with mock.patch("serve.engine.modelfile.dialect_for", return_value=mock.Mock(in_engine_vision=True, vision_layers_key="")):
            cfg = modelfile.model_config(modelfile.ModelSpec(path, vision="dynamic"), str(self.engine_bin))
        self.assertEqual(cfg["vision"]["engine_bin"], cfg["engine_bin"])   # the encoder is the engine process
        self.assertEqual(cfg["vision"]["mode"], "dynamic")

    def test_mistral5_embedded_vision(self):
        kv = {"general.architecture": "mistral5", "mistral5.vision.block_count": 30}
        path = self.build(meta={"gguf_kv": kv})
        cfg = modelfile.model_config(modelfile.ModelSpec(path, vision="dynamic"), str(self.engine_bin))
        self.assertEqual(cfg["vision"]["mode"], "dynamic")
        self.assertEqual(cfg["args"], ["--model", path, "--vision"])
        with self.assertRaisesRegex(ValueError, "dynamic"):
            modelfile.model_config(modelfile.ModelSpec(path, vision="cpu"), str(self.engine_bin))

    def test_mistral5_text_pack_rejects_vision(self):
        path = self.build(meta={"gguf_kv": {"general.architecture": "mistral5"}})
        with self.assertRaisesRegex(ValueError, "no image encoder"):
            modelfile.model_config(modelfile.ModelSpec(path, vision="dynamic"), str(self.engine_bin))

    def test_error_when_the_sidecar_is_missing(self):
        path = self.build(vision=True)
        with self.assertRaisesRegex(ValueError, "basalt-vision"):
            modelfile.model_config(modelfile.ModelSpec(path, vision="1"), str(self.engine_bin))

    def test_error_when_the_model_has_no_projector(self):
        path = self.build(vision=False)
        (self.engine_bin.parent / "basalt-vision").write_text("")
        with self.assertRaisesRegex(ValueError, "projector"):
            modelfile.model_config(modelfile.ModelSpec(path, vision="cpu"), str(self.engine_bin))


class Cli(Tmp):
    def run_main(self, *argv):
        """main() through the registration, with a stand-in listener: the SystemExit of a start that stopped at once,
        else an object whose `code` is the exit code once every model has been checked."""
        import types
        from serve import server
        made = []

        class Spy(server.Registry):
            def __init__(self, *a):
                super().__init__(*a)
                made.append(self)
        real_sleep = time.sleep

        def sleep(seconds):
            if threading.current_thread() is not threading.main_thread():
                return real_sleep(seconds)               # the helper threads' own waits
            reg = made[0]
            first = reg.slots[0].svc
            if reg.done and reg.fatal is None and (first is None or first.boot_error is None):
                raise KeyboardInterrupt
            real_sleep(0.01)
        # port 0: the start's port probe never meets a server already running on the box
        with mock.patch.object(sys, "argv", ["server", "--port", "0", *argv]), mock.patch.object(server, "serve", return_value=mock.MagicMock()), \
                mock.patch.object(server, "signal"), \
                mock.patch.object(server, "Registry", Spy), mock.patch.object(server.time, "sleep", sleep):
            try:
                return types.SimpleNamespace(code=server.main())
            except SystemExit as e:
                return e

    def test_model_needs_an_engine_binary_and_a_valid_gpu(self):
        path = self.build()
        err = io.StringIO()
        with mock.patch("sys.stderr", err):
            e = self.run_main("--model", path)
        self.assertEqual(getattr(e, "code", None), 2)
        self.assertIn("engine binary", err.getvalue())
        err = io.StringIO()
        with mock.patch("sys.stderr", err):
            e = self.run_main("--model", path, "--engine-bin", str(self.engine_bin), "--gpu", "x")
        self.assertEqual(getattr(e, "code", None), 2)

    def test_vision_flags_reach_model_config(self):
        from serve import server
        path = self.build(vision=True)
        base = ["--model", path, "--engine-bin", str(self.engine_bin), "--gpu", "0"]
        for flags, want in (([], False), (["--vision", "1"], "1"),
                            (["--vision", "dynamic"], "dynamic"), (["--vision", "cpu"], "cpu"), (["--vision", "off"], False)):
            with mock.patch.object(modelfile, "model_config", side_effect=ValueError("stop")) as mc, \
                    mock.patch("sys.stderr", io.StringIO()):
                self.run_main(*base, *flags)
            self.assertEqual(mc.call_args.args[0].vision, want, flags)

    def test_vision_without_sidecar_is_a_startup_error(self):
        path = self.build(vision=True)
        err = io.StringIO()
        with mock.patch("serve.start_models.gpu_card_name", return_value="GeForce RTX 4090"), mock.patch("sys.stderr", err):
            e = self.run_main("--model", path, "--engine-bin", str(self.engine_bin), "--gpu", "0", "--vision", "1")
        self.assertEqual(getattr(e, "code", None), 2)
        self.assertIn("basalt-vision", err.getvalue())

    def test_vision_numbered_card_needs_only_to_exist(self):
        path = self.build(vision=True)
        (self.engine_bin.parent / "basalt-vision").write_text("")
        base = ["--model", path, "--engine-bin", str(self.engine_bin), "--gpu", "0"]

        def plan(engine_bin, path, value, words, mode=None, share=None):        # the engine's own choice for --gpu 0
            return {"devices": [0], "cards": [{"smi": 0}], "notes": [], "warning": None}
        def name(index):                                 # nvidia-smi knows card 9 (an older card), not card 8
            return None if index == 8 else "GeForce RTX 3070"
        with mock.patch("serve.start_models.model_plan", side_effect=plan), \
                mock.patch("serve.start_models.gpu_card_name", side_effect=name):
            e = self.run_main(*base, "--vision", "9", "--lazy")   # a non-Blackwell card gets through the checks
        self.assertEqual(getattr(e, "code", None), 0)
        with mock.patch("serve.start_models.model_plan", side_effect=plan), \
                mock.patch("serve.start_models.gpu_card_name", side_effect=name), \
                mock.patch("sys.stderr", io.StringIO()) as err:
            e = self.run_main(*base, "--vision", "8")   # only a card that is not there fails at startup
        self.assertEqual(getattr(e, "code", None), 2)
        self.assertIn("vision: GPU 8 is not found by nvidia-smi", err.getvalue())


if __name__ == "__main__":
    unittest.main()
