"""--mtp-checkpoint: the draft layer of a pack converted from a GGUF, from Qwen's checkpoint (split from test_convert.py)."""
import contextlib
import io
import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import convert  # noqa: E402
import hc8 as H  # noqa: E402
import test_convert  # noqa: E402
from model_file import ModelFile, append_section  # noqa: E402


class MtpCheckpointTest(unittest.TestCase):
    # test_convert.ConvertTest's tiny model and helpers; the class itself is not imported, so its tests run once
    setUp = test_convert.ConvertTest.setUp
    tearDown = test_convert.ConvertTest.tearDown
    args = test_convert.ConvertTest.args
    planned = test_convert.ConvertTest.planned
    mixed_gguf = test_convert.ConvertTest.mixed_gguf

    def mtp_checkpoint(self, seed: int) -> Path:
        """A checkpoint directory holding only a draft layer: config.json and one shard of mtp.* tensors."""
        from test_checkpoint import bf16, write_safetensors
        d = self.t / f"ck{seed}"
        d.mkdir()
        h, ff, ne, r, hd = 128, 64, 2, 32, 64
        (d / "config.json").write_text(json.dumps({"hidden_size": h, "moe_intermediate_size": ff, "num_experts": ne}))
        shapes = {"mtp.fc_embedding.weight": (h, h), "mtp.hyper_connection_mixer.hc_norm.weight": (hd,),
                  "mtp.layers.0.mlp.gate.weight": (ne, h),
                  "mtp.layers.0.mlp.experts.gate_up_proj": (ne, 2 * ff, h), "mtp.layers.0.mlp.experts.down_proj": (ne, h, ff)}
        for n in ("hyper_connection_mixer", "layers.0.attn_hyper_connection"):
            shapes[f"mtp.{n}.input_mix_weight_down.weight"] = (r, hd)
            shapes[f"mtp.{n}.input_mix_weight_up.weight"] = (hd, r)
        rng = np.random.default_rng(seed)
        write_safetensors(d / "model-00001-of-00001.safetensors",
                          {n: ("BF16", shp, bf16((rng.integers(-64, 64, size=shp) / 64).astype(np.float32)).tobytes())
                           for n, shp in shapes.items()})
        return d

    def test_sections_from_a_one_copy_pack_takes_the_draft_layer_from_mtp_checkpoint(self):
        # BASE as --one-copy leaves it (its MTP layer's matrices only in hc_fp8, not copied); --mtp-checkpoint supplies the
        # layer instead, and BASE still gives the draft vocabulary and the block drafter
        import checkpoint as C
        import pack_vision
        self.vision = pack_vision.vision_sections
        base = self.t / "base.basalt"
        convert.convert(self.args(out=str(base)))
        meta = json.loads(ModelFile(str(base)).read("meta"))
        meta.update(mtp={"draft_vocab": True}, dflash2={"section": "dflash2", "bytes": 64},
                    hc_fp8={"tensors": {"mtp.attn_hyper_connection.input_mix_weight_down.weight": {}}})
        sections = {"mtp/dense": b"\0" * 64, "mtp/dense.index": b"attn_hyper_connection.hc_norm.weight f32 1 8 0 32\n",
                    "mtp/experts": b"\0" * 64, "mtp/draft_vocab": b"\1" * 16, "dflash2": bytes(range(64))}
        for i, (name, data) in enumerate(sections.items()):
            (self.t / "section.bin").write_bytes(data)
            append_section(str(base), name, str(self.t / "section.bin"), json.dumps(meta).encode(), str(self.t / f"undo{i}"))
        path, _ = self.mixed_gguf(["Q6_K", "Q5_K"])
        ck = self.mtp_checkpoint(1)
        kw = dict(gguf=[str(path)], sections_from=str(base), mmproj=None, name="Mixed", mtp_checkpoint=str(ck), workers=2)
        planned = self.planned(out=str(self.t / "new.basalt"), **kw)
        with contextlib.redirect_stdout(io.StringIO()) as log:
            convert.convert(self.args(out=str(self.t / "new.basalt"), **kw))
        self.assertNotIn("left out", log.getvalue())
        m = ModelFile(str(self.t / "new.basalt"))
        self.assertEqual(planned, {k: m.sections[k][1] for k in m.names()})
        for n in m.names():
            self.assertTrue(m.verify(n), n)
        want = C.CheckpointMtp(C.Checkpoint(ck))
        self.assertEqual(m.read("mtp/dense"), b"".join(want.dense_chunks()))
        self.assertEqual(m.read("mtp/dense.index"), want.dense_index())
        self.assertEqual(m.read("mtp/experts"), b"".join(want.expert_chunks()))
        self.assertEqual((m.read("dflash2"), m.read("mtp/draft_vocab")), (bytes(range(64)), b"\1" * 16))
        # hc8 holds the draft layer's matrices, made from the new mtp/dense
        self.assertEqual(sorted(n for n in H.read_table(m.read("hc8")) if n.startswith("mtp.")),
                         sorted("mtp." + want.dense_name(n) for n in want.names if "input_mix_weight" in n))
        new = json.loads(m.read("meta"))
        self.assertEqual(set(new["sections_from"]["copied"]), {"vision/mmproj", "mtp/draft_vocab", "dflash2"})
        self.assertEqual({k: new["mtp"][k] for k in ("from", "draft_vocab", "source_sha256")},
                         {"from": "checkpoint mtp.*", "draft_vocab": True, "source_sha256": want.source_sha256()})
        self.assertEqual([r["path"] for r in new["mtp"]["checkpoint"]], ["model-00001-of-00001.safetensors"])

    def test_mtp_checkpoint_refusals(self):
        path, _ = self.mixed_gguf(["Q6_K", "Q5_K"])
        script = str(Path(convert.__file__))
        for args, msg in ((["--gguf", str(path), "--mtp-checkpoint", str(self.t), "--out", str(self.t / "x.basalt")],
                           "--mtp-checkpoint goes with --gguf and --sections-from"),
                          (["--gguf", str(path), "--sections-from", str(self.t / "b"), "--mtp-checkpoint", str(self.t / "none"),
                            "--out", str(self.t / "x.basalt")], "missing input")):
            run = subprocess.run([sys.executable, script, *args], capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn(msg, run.stderr)

if __name__ == "__main__":
    unittest.main()
