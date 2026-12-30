"""Tiny, CPU-only native audio fixtures. No hub, model, GPU or safetensors runtime needed."""
import contextlib
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import audio_pack as A  # noqa: E402
import patch_audio  # noqa: E402
import convert  # noqa: E402
from test_checkpoint import needs_regex  # noqa: E402
from test_convert import TinyConversion  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402
from pack_audio import PREFIX, SHARD, Projector, add_audio, prepare_audio  # noqa: E402

SHAPES = {"tower.proj.weight": (2, 3), "head.linear.weight": (4, 1)}
TOKENS = ["Ġhello", "world"]


def tiny_schema(case):
    for p in (patch("serve.engine.acoustic.shapes", return_value=SHAPES), patch.object(A, "BLANK", 2),
              patch.object(A, "UNKNOWN", 3)):
        p.start()
        case.addCleanup(p.stop)


def safetensors(path, data):
    head = {}
    buf = bytearray()
    for name, (dtype, x) in data.items():
        head[name] = {"shape": x.shape, "dtype": dtype, "data_offsets": [len(buf), len(buf) + x.nbytes]}
        buf += x.tobytes()
    info = json.dumps(head).encode()
    info += b" " * (-len(info) % 8)
    path.write_bytes(struct.pack("<Q", len(info)) + info + buf)


def donors(path, start=10):
    tower, head = path / "tower", path / "head"
    tower.mkdir(parents=True)
    head.mkdir()
    safetensors(tower / "model.safetensors", {
        "thinker.language_model.unrelated": ("F32", np.ones(3, dtype="<f4")),
        "thinker.audio_tower.proj.weight": ("BF16", np.arange(start, start + 6, dtype="<u2").reshape(2, 3)),
    })
    safetensors(head / "ctc_head.safetensors", {
        "linear.weight": ("F32", np.arange(4, dtype="<f4").reshape(4, 1)),
    })
    (tower / "vocab.json").write_text(json.dumps({"world": 0, "unused": 1, "Ġhello": 2}))
    (head / "vocab_compact.json").write_text(json.dumps({"blank_id": 2, "unk_id": 3, "compact_to_qwen": [2, 0]}))
    return ["--tower", str(tower), "--head", str(head)]


def write_model(path, start=10):
    args = donors(path, start)
    gguf = path / "audio.gguf"
    patch_audio.main([*args, "--out", str(gguf)])
    return gguf


class AudioConversion(TinyConversion):
    arch_name = "qwen4exp"

    def test_joined_gguf_matches_separate_projector(self):
        import verify_pack
        tiny_schema(self)
        self.writer.add("tokenizer.chat_template", "{{ x }}")
        self.writer.write(self.gguf)
        audio = write_model(self.t / "speech")
        merged = self.t / "combined.gguf"
        patch_audio.main(["--checkpoint", str(self.gguf), "--audio", str(audio), "--out", str(merged)])
        host = A.GGUFFile(self.gguf)
        host_vocab = host.metadata["tokenizer.ggml.tokens"]
        self.tok["vocab.json"] = json.dumps({t: i for i, t in enumerate(host_vocab)}).encode()
        joined = A.GGUFFile(merged)
        payload = self.gguf.read_bytes()[host.data_start:]
        self.assertEqual(merged.read_bytes()[joined.data_start:][:len(payload)], payload)
        self.assertEqual(joined.tensors[:len(host.tensors)], host.tensors)
        self.assertEqual(joined.tensors[-1].name, "basalt_audio.head.linear.weight")
        convert.convert(self.args(audio=audio))
        expected = self.model()
        out = self.t / "from-combined.basalt"
        convert.convert(self.args(gguf=[str(merged)], out=str(out)))
        actual = ModelFile(str(out))
        self.assertEqual(set(actual.names()), set(expected.names()))
        for name in set(actual.names()) - {"meta"}:
            self.assertEqual(actual.read(name), expected.read(name), name)
        meta = json.loads(actual.read("meta"))
        for group in ("gguf_kv", "tensors"):
            self.assertFalse(any(n.startswith("basalt_audio.") for n in meta[group]))
        with self.assertRaisesRegex(SystemExit, "already contains audio"):
            convert.convert(self.args(gguf=[str(merged)], audio=audio, force=True))
        self.assertTrue(verify_pack.verify(str(out), str(merged), workers=1))
        with merged.open("r+b") as f:
            f.seek(joined.data_start + joined.tensors[-1].offset)
            f.write(b"!")
        self.assertFalse(verify_pack.verify(str(out), str(merged), workers=1))

    def test_audio_preserved_and_replaced(self):
        tiny_schema(self)
        audio = write_model(self.t / "speech")
        self.assertEqual(self.planned(audio=audio)["audio/mmproj"], audio.stat().st_size)
        convert.convert(self.args(audio=audio))
        base = self.model()
        out = str(self.t / "copy.basalt")
        args = self.args(sections_from=base.path, out=out, mmproj=None)
        convert.convert(args)
        copied = ModelFile(out)
        meta = json.loads(copied.read("meta"))
        self.assertEqual(base.read("audio/mmproj"), audio.read_bytes())
        for section in [name for name in base.names() if name.startswith("audio/")]:
            self.assertIn(section, meta["sections_from"]["copied"])
            self.assertEqual(copied.read(section), base.read(section))
        args.audio, args.force = write_model(self.t / "second", start=100), True
        expected = args.audio.read_bytes()
        self.assertNotEqual(expected, audio.read_bytes())
        convert.convert(args)
        replacement = ModelFile(out)
        self.assertEqual(replacement.read("audio/mmproj"), expected)
        self.assertEqual(replacement.read("vision/mmproj"), base.read("vision/mmproj"))
        args.audio = None
        with open(base.path, "r+b") as f:
            f.seek(base.section("audio/mmproj")[0])
            f.write(b"!")
        with self.assertRaisesRegex(SystemExit, "SHA-256"):
            convert.convert(args)
        self.assertEqual(ModelFile(out).read("audio/mmproj"), expected)


class AudioPackTest(unittest.TestCase):
    def setUp(self):
        tiny_schema(self)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)

    def test_glm_preserves_fragment_ids_and_schema(self):
        from audio_gguf import merge_audio, split_audio
        from gguf_writer import GGUFWriter

        from tools.tokenizer import BYTE_TO_UNICODE

        tower, head = self.d / "glm", self.d / "head"
        tower.mkdir()
        head.mkdir()
        safetensors(tower / "model.safetensors", {
            "audio_tower.proj.weight": ("BF16", np.arange(6, dtype="<u2").reshape(2, 3)),
            "language_model.unused": ("F32", np.ones(1, dtype="<f4")),
        })
        safetensors(head / "ctc_head.safetensors", {
            "linear.weight": ("F32", np.arange(4, dtype="<f4").reshape(4, 1)),
        })
        config = {"encoder_family": "glm-asr-nano", "base_encoder": "zai-org/GLM-ASR-Nano-2512",
                  "frame_rate_hz": 50, "sample_rate": 16000, "num_heads": 8,
                  "encoder_dim": 1280, "vocab_size": 4, "blank_id": 3}
        (head / "config.json").write_text(json.dumps(config))
        pieces = [BYTE_TO_UNICODE[b] for b in "é".encode()]
        tokenizer = {"model": {"vocab": {p: i for i, p in enumerate(pieces)}},
                     "added_tokens": [{"id": 2, "content": "[MASK]"}]}
        (tower / "tokenizer.json").write_text(json.dumps(tokenizer))
        labels = head / "tokens-phase2.txt"
        labels.write_text('"\ufffd"\t0\n"\ufffd"\t1\n"[MASK]"\t2\n"<blank>"\t3\n', encoding="utf8")
        with patch.object(A, "GLM_BLANK", 3):
            projector = Projector.from_donors(tower, head)
            self.assertEqual(projector.tokens, pieces + ["[MASK]"])
            self.assertEqual(projector.schema, A.GLM)
            projector.write_shard(self.d / SHARD)
            restored = Projector.from_checkpoint(self.d)
            self.assertEqual(restored.schema, A.GLM)
            self.assertEqual(restored.header(), projector.header())
            w = GGUFWriter()
            w.add("general.architecture", "qwen4exp")
            w.add_f32("w", np.ones(16, dtype="<f4"))
            joined = self.d / "joined.gguf"
            merge_audio(w.write(self.d / "host.gguf"), restored, joined)
            g = A.GGUFFile(joined)
            self.assertNotIn(PREFIX + "unk_id", g.metadata)
            g.metadata[PREFIX + "unk_id"] = 4
            with self.assertRaisesRegex(ValueError, "invalid embedded audio metadata"):
                split_audio([g])
            del g.metadata[PREFIX + "unk_id"]
            self.assertEqual(split_audio([g]).header(), projector.header())
            labels.write_text('"a"\t0\n"b"\t1\n"[MASK]"\t2\n"<blank>"\t3\n')
            with self.assertRaisesRegex(ValueError, "disagrees"):
                Projector.from_donors(tower, head)

    def test_gguf_and_existing_pack(self):
        gguf = write_model(self.d)
        src, pack = self.d / "source.basalt", self.d / "result.basalt"
        w = ModelWriter(str(src))
        w.add_bytes("meta", b'{"format":"basalt","gguf_kv":{"general.architecture":"qwen4exp"}}')
        w.add_bytes("gguf", b"GSQ")
        w.add_bytes("vision/mmproj", b"vision")
        w.add_bytes("audio/other", b"keep")
        w.close()
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()) as err:
            patch_audio.main(["--checkpoint", str(src), "--audio", str(gguf), "--out", str(src)])
        self.assertIn("output already exists", err.getvalue())
        self.assertFalse(A.has_audio(src))
        patch_audio.main(["--checkpoint", str(src), "--audio", str(gguf), "--out", str(pack)])
        m = ModelFile(str(pack))
        for name in ModelFile(str(src)).names():
            self.assertEqual(m.read(name), ModelFile(str(src)).read(name))
        self.assertEqual(m.read(A.SECTION), gguf.read_bytes())
        self.assertTrue(A.has_audio(pack))
        weights, tokens = A.load_audio(pack)
        self.assertEqual(tokens, TOKENS)
        self.assertEqual(set(weights), SHAPES.keys())
        self.assertFalse(weights["tower.proj.weight"].flags.writeable)
        self.assertEqual(weights["tower.proj.weight"].dtype, np.uint16)
        self.assertEqual(weights["head.linear.weight"].dtype, np.float32)
        np.testing.assert_array_equal(weights["tower.proj.weight"], np.arange(10, 16).reshape(2, 3))
        np.testing.assert_array_equal(weights["head.linear.weight"], np.arange(4).reshape(4, 1))
        del weights
        with pack.open("r+b") as f:
            off, size = m.section(A.SECTION)
            f.seek(off + size - 1)
            f.write(b"!")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            A.load_audio(pack)

    @needs_regex
    def test_checkpoint_then_replace_audio_from_part_one(self):
        import qwen4moe_fixture as qwen
        import verify_mistral5
        import verify_museglimmer
        from test_checkpoint_mistral5 import make_release
        from test_checkpoint_museglimmer import Release

        audio = write_model(self.d / "one")
        replacement = write_model(self.d / "two", start=100)
        for arch in ("qwen4exp", "mistral5", "museglimmer"):
            with self.subTest(arch=arch):
                src = self.d / arch
                src.mkdir()
                if arch == "qwen4exp":
                    spec, _ = qwen.build(src)
                    qwen.tokenizer_files(src, spec.vocab)
                elif arch == "mistral5":
                    make_release(src, np.random.default_rng(5))
                else:
                    Release(src)
                args = ["convert.py", "--checkpoint", str(src), "--audio", str(audio), "--workers", "1",
                        "--max-part-gb", "0.012", "--out", str(self.d / f"{arch}.basalt")]
                with patch.object(sys, "argv", args), patch.object(convert, "_PART_CUT", None), \
                        patch.object(ModelWriter, "section_limit", None):
                    convert.main()
                    parts = convert.cut_into_parts()
                self.assertGreater(len(parts), 1)
                original = ModelFile(parts[0])
                self.assertEqual(original.read(A.SECTION), audio.read_bytes())
                self.assertEqual(json.loads(original.read("meta"))["gguf_kv"]["general.architecture"], arch)
                out = str(self.d / f"{arch}-replaced.basalt")
                patch_audio.main(["--checkpoint", parts[0], "--audio", str(replacement), "--out", out])
                patched = ModelFile(out)
                self.assertEqual(patched.read(A.SECTION), replacement.read_bytes())
                self.assertEqual(original.read(A.SECTION), audio.read_bytes())
                self.assertCountEqual(patched.names(), original.names())
                for name in patched.names():
                    self.assertTrue(patched.verify(name), name)
                    if name != A.SECTION:
                        self.assertEqual(patched.sections[name][2], original.sections[name][2], name)
                if arch == "mistral5":
                    self.assertTrue(verify_mistral5.verify(out, str(src), workers=1))
                elif arch == "museglimmer":
                    self.assertTrue(verify_museglimmer.verify(out, str(src)))

    def test_reject_unsupported_conflicting_or_damaged_host(self):
        audio = write_model(self.d)
        src, dst = self.d / "host.basalt", self.d / "new.basalt"
        for arch, general, corrupt in (("gemma4", "gemma4", False), ("mistral5", "museglimmer", False),
                                       ("mistral5", None, False), ("mistral5", "mistral5", True)):
            w = ModelWriter(str(src))
            w.add_bytes("meta", json.dumps({"arch": arch, "gguf_kv": {"general.architecture": general}}).encode())
            w.add_bytes("gguf", b"weights")
            w.close()
            if corrupt:
                with src.open("r+b") as f:
                    f.seek(ModelFile(str(src)).section("gguf")[0])
                    f.write(b"!")
            args = ["--checkpoint", str(src), "--audio", str(audio), "--out", str(dst)]
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()) as err:
                patch_audio.main(args)
            self.assertIn("SHA-256" if corrupt else "expected", err.getvalue())
            self.assertFalse(dst.exists())

    def checkpoint(self, single):
        src, dst = self.d / "flash", self.d / "patched"
        src.mkdir()
        (src / "config.json").write_text('{"model_type":"qwen4_exp"}')
        (src / "README.md").write_text("---\nlicense: apache-2.0\n---")
        (src / "tiktoken.model").write_text("YQ== 0")
        (src / "private.json").write_text("{}")
        self.host = src / ("model.safetensors" if single else "model-00001-of-00001.safetensors")
        safetensors(self.host, {"decoder": ("BF16", np.ones(2, dtype="<u2"))})
        if not single:
            index = {"weight_map": {"decoder": self.host.name}, "metadata": {"total_size": 4}}
            (src / patch_audio.INDEX).write_text(json.dumps(index))
        return dst, [*donors(self.d), "--checkpoint", str(src), "--out", str(dst)]

    def test_single_file_becomes_indexed_and_reexportable(self):
        dst, args = self.checkpoint(True)
        orig = self.host.read_bytes()
        patch_audio.main(args + ["--copy"])
        self.assertFalse((dst / "model.safetensors").exists())
        self.assertFalse((dst / "private.json").exists())
        for filename in ("tiktoken.model", "README.md"):
            self.assertEqual((dst / filename).read_bytes(), (self.host.parent / filename).read_bytes())
        self.assertEqual(self.host.read_bytes(), orig)
        self.assertFalse((self.host.parent / SHARD).exists())
        index = json.loads((dst / patch_audio.INDEX).read_bytes())
        host_shard = dst / index["weight_map"]["decoder"]
        self.assertEqual(host_shard.read_bytes(), orig)
        self.assertFalse(host_shard.samefile(self.host))
        self.assertEqual(index["metadata"]["total_size"], 4 + 12 + 16)
        self.assertEqual(index["weight_map"][PREFIX + "tower.proj.weight"], SHARD)
        self.assertEqual(len(index["weight_map"]), 3)
        p = Projector.from_checkpoint(dst)
        self.assertEqual(p.tokens, TOKENS)
        gguf = self.d / "projector.gguf"
        patch_audio.main(["--checkpoint", str(dst), "--out", str(gguf)])
        self.assertEqual(gguf.read_bytes(), write_model(self.d / "direct").read_bytes())
        from gguf_writer import GGUFWriter
        w = GGUFWriter()
        w.add("general.architecture", "qwen4exp")
        w.add_f32("w", np.ones(16, dtype="<f4"))
        host = w.write(self.d / "host.gguf")
        outputs = []
        for i, source in enumerate((dst, gguf)):
            result = self.d / f"joined-{i}.gguf"
            patch_audio.main(["--checkpoint", str(host), "--audio", str(source), "--out", str(result)])
            outputs.append(result.read_bytes())
        self.assertEqual(*outputs)

    def test_auto_detect_shard(self):
        import argparse
        import convert
        dst, args = self.checkpoint(False)
        patch_audio.main(args)
        from checkpoint import Checkpoint
        self.assertEqual(set(Checkpoint(dst).t), {"decoder"})
        ns = argparse.Namespace(audio=None, gguf=None, checkpoint=dst, out=self.d / "model.basalt",
                                sections_from="BASE", requant_dense_q6k=False)
        prepare_audio(argparse.ArgumentParser(), ns)
        writer = ModelWriter(str(ns.out))
        try:
            add_audio(convert.Job(writer), ns)
            writer.close()
        finally:
            writer.f.close()
        weights, tokens = A.load_audio(ns.out)
        self.assertEqual(tokens, TOKENS)
        self.assertEqual(set(weights), SHAPES.keys())

    def test_fp4_local_nested_weights(self):
        dst, args = self.checkpoint(False)
        src = self.host.parent
        (src / "tensors").mkdir()
        rel = "tensors/" + self.host.name
        self.host.rename(src / rel)
        (src / patch_audio.INDEX).write_text(json.dumps({"weight_map": {"decoder": rel}}))
        patch_audio.main(args)
        self.assertEqual((dst / rel).read_bytes(), (src / rel).read_bytes())
        self.assertEqual(json.loads((dst / patch_audio.INDEX).read_bytes())["weight_map"]["decoder"], rel)

    def test_reject_wrong_token_ids_and_partial_shards(self):
        dst, args = self.checkpoint(False)
        compact = self.d / "head" / "vocab_compact.json"
        compact.write_text('{"blank_id":3,"unk_id":2,"compact_to_qwen":[2,0]}')
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            patch_audio.main(args)
        self.assertFalse(dst.exists())
        compact.write_text('{"blank_id":2,"unk_id":3,"compact_to_qwen":[2,0],"qwen_to_compact":{"2":1,"0":0}}')
        with self.assertRaisesRegex(ValueError, "inconsistent compact"):
            Projector.from_donors(self.d / "tower", self.d / "head")
        compact.write_text('{"blank_id":2,"unk_id":3,"compact_to_qwen":[2,0]}')
        (self.host.parent / patch_audio.INDEX).write_text('{"weight_map":{"wrong":"missing.safetensors"}}')
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            patch_audio.main(args)
        self.assertFalse(dst.exists())

    def test_join_preserves_alignment_and_split_counts(self):
        from gguf_writer import GGUFWriter
        from audio_gguf import merge_audio, split_audio
        w = GGUFWriter(alignment=64)
        w.add("general.alignment", 64, "u32")
        w.add("general.architecture", "qwen4exp")
        w.add("split.tensors.count", 1, "i32")
        w.add("split.count", 1, "u16")
        w.add_f32("w", np.ones(16, dtype="<f4"))
        host, output = w.write(self.d / "host.gguf"), self.d / "joined.gguf"
        p = Projector.from_gguf(write_model(self.d / "speech"))
        merge_audio(host, p, output)
        g = A.GGUFFile(output)
        self.assertEqual(g.metadata["split.tensors.count"], 3)
        self.assertEqual(g.data_start % 64, 0)
        self.assertTrue(all(t.offset % 64 == 0 for t in g.tensors))
        self.assertEqual(split_audio([g]).tokens, TOKENS)
        self.assertEqual(g.metadata["split.tensors.count"], 1)
        with self.assertRaisesRegex(ValueError, "already contains audio"):
            merge_audio(output, p, self.d / "duplicate.gguf")
        w.add("split.count", 2, "u16")
        with self.assertRaisesRegex(ValueError, "not a shard"):
            merge_audio(w.write(host), p, self.d / "split.gguf")

    def test_reject_truncated_or_wrong_shape(self):
        gguf = write_model(self.d)
        with self.assertRaisesRegex(ValueError, "length"):
            A.read_projector(gguf, 0, gguf.stat().st_size - 1)
        with patch("serve.engine.acoustic.shapes", return_value={"tower.proj.weight": (3, 2)}):
            with self.assertRaisesRegex(ValueError, "expected"):
                A.read_projector(gguf, 0, gguf.stat().st_size)


if __name__ == "__main__":
    unittest.main()
