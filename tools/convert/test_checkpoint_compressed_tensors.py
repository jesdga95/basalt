"""checkpoint.py reads compressed-tensors' NVFP4 experts (llm-compressor's nvfp4-pack-quantized: `weight_packed`, `weight_scale`,
`weight_global_scale`) as it reads Model Optimizer's (`weight`, `weight_scale`, `weight_scale_2`): the same codes and scales, and the
tensor scale weight_scale_2 = 1 / weight_global_scale. A tiny checkpoint is written in Model Optimizer's names, then again in
compressed-tensors' names, and both must give the same expert blobs.

    python3 -m unittest discover -s tools/convert -p 'test_checkpoint_compressed_tensors.py'"""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checkpoint as C  # noqa: E402
import model_sections as S  # noqa: E402
from test_checkpoint import write_safetensors  # noqa: E402
from test_checkpoint_qwen4moe import build  # noqa: E402


def to_compressed_tensors(src: Path, dst: Path):
    ck = C.Checkpoint(src)
    tens = {}
    for name, (_, _, dt, shape, _) in ck.t.items():
        raw = ck.raw(name).tobytes()
        if ".mlp.experts." in name and name.endswith(".weight") and dt == "U8":
            tens[name + "_packed"] = (dt, shape, raw)
        elif ".mlp.experts." in name and name.endswith(".weight_scale_2"):
            gs = (np.float32(1.0) / np.frombuffer(raw, "<f4")[0]).astype("<f4")
            tens[name.replace("weight_scale_2", "weight_global_scale")] = ("F32", [1], gs.tobytes())
        elif ".mlp.experts." in name and name.endswith(".input_scale"):
            tens[name.replace("input_scale", "input_global_scale")] = (dt, [1], raw)
        else:
            tens[name] = (dt, shape, raw)
    write_safetensors(dst / "model-00001-of-00001.safetensors", tens)
    for f in src.iterdir():
        if f.suffix != ".safetensors" and f.is_file():
            shutil.copy(f, dst / f.name)


class CompressedTensorsExpertsTest(unittest.TestCase):
    def test_same_blobs_as_model_optimizers_names(self):
        with tempfile.TemporaryDirectory() as t:
            a, b = Path(t, "modelopt"), Path(t, "ct")
            a.mkdir(); b.mkdir()
            build(a)
            to_compressed_tensors(a, b)
            ea, eb = C.CheckpointExperts(C.Checkpoint(a)), C.CheckpointExperts(C.Checkpoint(b))
            self.assertEqual(ea.layout, eb.layout)
            for l in range(ea.n_layers):
                ba = C._expert_job((ea.entries[l], ea.n_expert))
                bb = C._expert_job((eb.entries[l], eb.n_expert))
                self.assertIsInstance(ba, bytes)
                self.assertIsInstance(bb, bytes)
                self.assertEqual(len(ba), len(bb))
                blob = ea.blob
                for e in range(ea.n_expert):
                    xa, xb = ba[e * blob:(e + 1) * blob], bb[e * blob:(e + 1) * blob]
                    body = blob - S.NVFP4_TAIL
                    self.assertEqual(xa[:body], xb[:body])               # codes and UE4M3 scales: bit for bit
                    ta, tb = np.frombuffer(xa[body:], "<f4"), np.frombuffer(xb[body:], "<f4")
                    np.testing.assert_allclose(ta, tb, rtol=2e-7)        # the tensor scales: one rounding of 1 / (1 / x)

    def test_a_nonpositive_global_scale_is_refused(self):
        with tempfile.TemporaryDirectory() as t:
            a, b = Path(t, "modelopt"), Path(t, "ct")
            a.mkdir(); b.mkdir()
            build(a)
            to_compressed_tensors(a, b)
            ck = C.Checkpoint(b)
            name = next(k for k in ck.t if k.endswith("weight_global_scale"))
            p, off, _, _, _ = ck.t[name]
            with open(p, "r+b") as f:
                f.seek(off); f.write(np.float32(0.0).tobytes())
            eb = C.CheckpointExperts(C.Checkpoint(b))
            out = [C._expert_job((eb.entries[l], eb.n_expert)) for l in range(eb.n_layers)]
            self.assertTrue(any(isinstance(o, str) and "weight_global_scale" in o for o in out))


if __name__ == "__main__":
    unittest.main()
