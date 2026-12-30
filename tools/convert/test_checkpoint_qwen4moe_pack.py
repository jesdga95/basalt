"""Standalone Qwen4-MoE packs, embedded drafters and vision settings."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_sections as S  # noqa: E402
import qwen4moe_spec as Q  # noqa: E402
import test_checkpoint_qwen35 as Q35T  # noqa: E402
from model_file import ModelFile, append_section  # noqa: E402
from test_checkpoint import bf16, needs_regex, write_safetensors  # noqa: E402
from qwen4moe_fixture import FIXTURE, PREFIX, build, tokenizer_files  # noqa: E402


@needs_regex
class StandalonePackTest(unittest.TestCase):
    """Standalone Qwen4 MoE packs with and without an embedded drafter."""

    def test_pack_from_the_checkpoint_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            d, out = Path(tmp) / "ck", Path(tmp) / "pack.basalt"
            d.mkdir()
            spec, _ = build(d)
            tokenizer_files(d, spec.vocab)
            cmd = [sys.executable, str(Path(__file__).with_name("convert.py")), "--checkpoint", str(d), "--workers", "2"]
            run = subprocess.run([*cmd, "--out", str(out)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            mf = ModelFile(str(out))
            names = set(mf.names())
            self.assertTrue({"dense", "dense.index", "experts", "experts.layout", "gguf", "hc8", "meta"} <= names)
            self.assertFalse([n for n in names if n.startswith(("mtp/", "vision/"))])
            meta = json.loads(mf.read("meta"))
            kv = meta["gguf_kv"]
            self.assertEqual(kv["general.architecture"], "qwen4exp")
            self.assertEqual(kv["qwen4exp.expert_count"], spec.experts)
            self.assertEqual((meta["mtp"], meta["vision"], meta["checkpoint"]["sections_from"]), (None, None, None))
            ple = meta["tensors"]["per_layer_token_embd.weight"]
            self.assertEqual(ple["shape"], [spec.ple_head_dim, spec.ple_rows(0)])
            self.assertEqual(meta["tensors"]["blk.3.attn_q.weight"]["shape"], [spec.hidden, spec.q_rows])
            other = Path(tmp) / "omitted.basalt"
            again = subprocess.run([*cmd, "--out", str(other), "--no-checkpoint-mtp"], capture_output=True, text=True)
            self.assertEqual(again.returncode, 0, again.stderr)
            omitted = ModelFile(str(other))
            self.assertEqual(omitted.names(), mf.names())
            for name in names:
                self.assertEqual(mf.read(name), omitted.read(name), name)

    def test_omit_embedded_mtp_preserves_target_sections(self):
        for sidecar in (True, False):
            with self.subTest(sidecar=sidecar):
                self.check_omitted_mtp(sidecar)

    def check_omitted_mtp(self, sidecar):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "ck"
            src.mkdir()
            spec = Q.Spec.from_text_config(FIXTURE["base"]["config"])
            h, ff, ne = spec.hidden, spec.moe_ff, spec.experts
            tensors = {}
            for name, shape in (("mtp.norm.weight", (h,)),
                                ("mtp.layers.0.mlp.experts.gate_up_proj", (ne, 2 * ff, h)),
                                ("mtp.layers.0.mlp.experts.down_proj", (ne, h, ff))):
                tensors[name] = ("BF16", shape, bf16(np.ones(shape, dtype=np.float32)).tobytes())
            build(src, extra=() if sidecar else tensors)
            tokenizer_files(src, spec.vocab)
            if sidecar:
                write_safetensors(src / "draft.safetensors", tensors)
            cmd = [sys.executable, str(Path(__file__).with_name("convert.py")), "--checkpoint", str(src), "--workers", "1"]
            full, target = Path(tmp) / "full.basalt", Path(tmp) / "target.basalt"
            for out, options in ((full, []), (target, ["--no-checkpoint-mtp"])):
                run = subprocess.run([*cmd, "--out", str(out), *options], capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            self.assertLess(target.stat().st_size, full.stat().st_size)
            before, after = ModelFile(str(full)), ModelFile(str(target))
            self.assertTrue({"mtp/dense", "mtp/dense.index", "mtp/experts"} <= set(before.names()))
            self.assertEqual(set(after.names()), {name for name in before.names() if not name.startswith("mtp/")})
            meta = json.loads(before.read("meta"))
            self.assertIsNotNone(meta["mtp"])
            shard = "model-00001-of-00001.safetensors"
            expected = ["draft.safetensors", shard] if sidecar else [shard]
            self.assertCountEqual([s["path"] for s in meta["sources"]], expected)
            meta["sources"] = [s for s in meta["sources"] if s["path"] == shard]
            meta["mtp"] = None
            self.assertEqual(json.loads(after.read("meta")), meta)
            for name in set(after.names()) - {"meta"}:
                self.assertEqual(after.read(name), before.read(name), name)

    def test_omit_mtp_requires_a_standalone_moe_conversion(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            cmd = [sys.executable, str(Path(__file__).with_name("convert.py")), "--checkpoint", tmp,
                   "--out", str(src / "out.basalt"), "--no-checkpoint-mtp"]
            for kind, options in (("qwen4", []), ("gemma4", []), ("qwen4_moe", ["--sections-from", "base.basalt"]),
                                  ("qwen4_moe", ["--requant-dense-q6k", "base.basalt"]),
                                  ("qwen4_moe", ["--drafter", tmp]), ("qwen4_moe", ["--dflash2", tmp]),
                                  ("qwen4_moe", ["--splice", "base.basalt", "--mtp"]),
                                  ("qwen4_moe", ["--into", "base.basalt", "--dense-i8", "both"])):
                with self.subTest(kind=kind, options=options):
                    (src / "config.json").write_text(json.dumps({"model_type": kind}))
                    run = subprocess.run([*cmd, *options], capture_output=True, text=True)
                    self.assertEqual(run.returncode, 2)
                    self.assertIn("error: --no-checkpoint-mtp", run.stderr)

    def test_pack_with_sections_from_uses_config_ple_head_dim(self):
        with tempfile.TemporaryDirectory() as tmp:
            d, base, out = Path(tmp) / "ck", Path(tmp) / "base.basalt", Path(tmp) / "out.basalt"
            d.mkdir()
            spec, _ = build(d)
            self.assertNotEqual(spec.ple_head_dim, S.PLE_DIM)
            tokenizer_files(d, spec.vocab)
            conv = str(Path(__file__).resolve().parent / "convert.py")
            r1 = subprocess.run([sys.executable, conv, "--checkpoint", str(d), "--out", str(base), "--workers", "2"],
                                capture_output=True, text=True)
            self.assertEqual(r1.returncode, 0, r1.stderr + r1.stdout)
            r2 = subprocess.run([sys.executable, conv, "--sections-from", str(base), "--checkpoint", str(d),
                                 "--out", str(out), "--workers", "2"], capture_output=True, text=True)
            self.assertEqual(r2.returncode, 0, r2.stderr + r2.stdout)
            meta = json.loads(ModelFile(str(out)).read("meta"))
            self.assertEqual(meta["tensors"]["per_layer_token_embd.weight"]["shape"], [spec.ple_head_dim, spec.ple_rows(0)])
            self.assertEqual(meta["checkpoint"]["sections_from"]["path"], base.name)

    def test_sections_from_copies_dflash2_and_leaves_out_an_mtp_layer_whose_matrices_only_hc_fp8_holds(self):
        # BASE as --one-copy leaves it (test_convert.py has the same for --gguf)
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            d, base, out = t / "ck", t / "base.basalt", t / "out.basalt"
            d.mkdir()
            spec, _ = build(d)
            tokenizer_files(d, spec.vocab)
            cmd = [sys.executable, str(Path(__file__).resolve().parent / "convert.py"), "--checkpoint", str(d), "--workers", "2"]
            run = subprocess.run([*cmd, "--no-checkpoint-mtp", "--out", str(base)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            meta = json.loads(ModelFile(str(base)).read("meta"))
            meta.update(mtp={"draft_vocab": True}, dflash2={"section": "dflash2", "bytes": 64},
                        hc_fp8={"tensors": {"mtp.attn_hyper_connection.input_mix_weight_down.weight": {}}})
            sections = {"mtp/dense": b"\0" * 64, "mtp/dense.index": b"attn_hyper_connection.hc_norm.weight f32 1 8 0 32\n",
                        "mtp/experts": b"\0" * 64, "mtp/experts.layout": b"# experts\n", "mtp/draft_vocab": b"\1" * 16,
                        "dflash2": bytes(range(64))}
            for i, (name, data) in enumerate(sections.items()):
                (t / "section.bin").write_bytes(data)
                append_section(str(base), name, str(t / "section.bin"), json.dumps(meta).encode(), str(t / f"undo{i}"))
            run = subprocess.run([*cmd, "--sections-from", str(base), "--out", str(out)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            self.assertIn("MTP layer keeps its hyper-connection matrices only in hc_fp8", run.stdout)
            m = ModelFile(str(out))
            new = json.loads(m.read("meta"))
            self.assertTrue({"mtp/dense", "mtp/dense.index", "mtp/experts", "mtp/experts.layout"}.isdisjoint(m.names()))
            self.assertEqual((m.read("dflash2"), m.read("mtp/draft_vocab")), (bytes(range(64)), b"\1" * 16))
            self.assertEqual((new["dflash2"], new["mtp"]), (meta["dflash2"], None))
            self.assertEqual(set(new["checkpoint"]["sections_from"]["copied"]), {"mtp/draft_vocab", "dflash2"})
            run = subprocess.run([*cmd, "--sections-from", str(base), "--mtp-dense", str(t / "section.bin"), "--out",
                                  str(t / "tuned.basalt")], capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("MTP layer cannot be copied", run.stderr + run.stdout)
            self.assertFalse((t / "tuned.basalt").exists())

    def test_a_tuned_mtp_dense_is_not_listed_as_copied(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            d, base, out = t / "ck", t / "base.basalt", t / "out.basalt"
            d.mkdir()
            spec, _ = build(d)
            tokenizer_files(d, spec.vocab)
            cmd = [sys.executable, str(Path(__file__).resolve().parent / "convert.py"), "--checkpoint", str(d), "--workers", "2"]
            run = subprocess.run([*cmd, "--no-checkpoint-mtp", "--out", str(base)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            meta = json.loads(ModelFile(str(base)).read("meta"))
            meta.update(mtp={"draft_vocab": True})
            sections = {"mtp/dense": b"\0" * 64, "mtp/dense.index": b"attn_hyper_connection.hc_norm.weight f32 1 8 0 32\n",
                        "mtp/experts": b"\0" * 64, "mtp/experts.layout": b"# experts\n", "mtp/draft_vocab": b"\1" * 16}
            for i, (name, data) in enumerate(sections.items()):
                (t / "section.bin").write_bytes(data)
                append_section(str(base), name, str(t / "section.bin"), json.dumps(meta).encode(), str(t / f"undo{i}"))
            (t / "tuned.bin").write_bytes(bytes(range(64)))
            b = ModelFile(str(base))
            for tuned in ([], ["--mtp-dense", str(t / "tuned.bin")]):
                run = subprocess.run([*cmd, "--sections-from", str(base), *tuned, "--force", "--out", str(out)],
                                     capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
                m = ModelFile(str(out))
                copied = json.loads(m.read("meta"))["checkpoint"]["sections_from"]["copied"]
                self.assertEqual(set(copied), set(sections) - ({"mtp/dense"} if tuned else set()))
                for name in copied:
                    self.assertEqual(m.read(name), b.read(name), name)
                self.assertEqual(m.read("mtp/dense"), bytes(range(64)) if tuned else b"\0" * 64)

    def test_pack_records_hyper_connection_side_file_in_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            d, out = Path(tmp) / "ck", Path(tmp) / "pack.basalt"
            d.mkdir()
            hc_key = PREFIX + "layers.0.attn_hyper_connection.hc_norm.weight"
            spec, _ = build(d, drop=(hc_key,))
            sh = spec.tensors()[hc_key]
            write_safetensors(d / "model-00001-weights.safetensors",
                              {hc_key: ("BF16", sh, bytes(2 * int(np.prod(sh))))})
            tokenizer_files(d, spec.vocab)
            run = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "convert.py"), "--checkpoint", str(d),
                                  "--out", str(out), "--workers", "2"], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            meta = json.loads(ModelFile(str(out)).read("meta"))
            self.assertEqual([s["path"] for s in meta["sources"]],
                             ["model-00001-of-00001.safetensors", "model-00001-weights.safetensors"])

    def test_vision_tower_image_settings_from_either_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            d, qwen35 = t / "ck", t / "qwen35"
            d.mkdir()
            qwen35.mkdir()
            tower = {k: v for k, v in Q35T.Fixture(qwen35).tens.items() if k.startswith("model.visual.")}
            spec, _ = build(d, extra=tower)
            tokenizer_files(d, spec.vocab)
            cfg = json.loads((d / "config.json").read_text())
            (d / "config.json").write_text(json.dumps(dict(cfg, vision_config=Q35T.VISION_CONFIG)))
            settings = {"image_mean": [0.5] * 3, "image_std": [0.25] * 3}

            def convert(out, *options):
                return subprocess.run([sys.executable, str(Path(__file__).with_name("convert.py")), "--checkpoint", str(d), "--out",
                                       str(t / out), "--workers", "2", *options], capture_output=True, text=True)
            packs = []
            for name, content in (("preprocessor_config.json", settings), ("processor_config.json", {"image_processor": settings})):
                (d / name).write_text(json.dumps(content))
                run = convert(name + ".basalt")
                self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
                packs.append(ModelFile(str(t / (name + ".basalt"))).read("vision/mmproj"))
                (d / name).unlink()
            self.assertEqual(*packs)
            before = set(t.iterdir())
            run = convert("neither.basalt")
            self.assertEqual(run.returncode, 1, run.stderr + run.stdout)
            self.assertEqual(run.stderr, f"convert: {d}: the vision tower needs image_mean and image_std in "
                                         "preprocessor_config.json or processor_config.json; --no-vision leaves the tower out\n")
            self.assertEqual(set(t.iterdir()), before)
            run = convert("text.basalt", "--no-vision")
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)


if __name__ == "__main__":
    unittest.main()
