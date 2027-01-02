"""A GLM-5.3-Flash NVFP4 checkpoint, converted through `convert.py --sections-from` and checked against the
checkpoint it consumed: the expert rows byte for byte, the layout the pack carries, the drafter sections the
builder copies, and every guard that refuses a checkpoint whose tensors are not NVFP4.

Nothing here needs the real `nvidia/GLM-5.3-Flash-NVFP4` checkpoint or a GPU. The base pack is the tiny fixture
`glm5next_tiny_pack.py` builds, the checkpoint is synthesized at that pack's own geometry, and the conversion runs
through the command line `docs/models/glm-5-3-flash.md` documents, so a rename of a flag or a tensor name fails."""
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import checkpoint as C  # noqa: E402
import checkpoint_glm5next as G  # noqa: E402
import convert  # noqa: E402
import glm5next_tiny_pack  # noqa: E402
from model_file import ModelFile  # noqa: E402
from model_sections import ConvertError  # noqa: E402

NVFP4 = 40                              # GGML_TYPE_NVFP4, the type the pack's expert rows are written as
SEED = 7                                # the checkpoint is random but fixed, so a failure is reproducible


def write_checkpoint(ck: Path, geometry: dict) -> int:
    """A one-shard safetensors checkpoint holding every routed expert tensor the builder reads, at the base pack's
    geometry, and its index. Returns the number of tensors."""
    n_embd = geometry["embedding_length"]
    n_ff = geometry["expert_feed_forward_length"]
    n_exp = geometry["expert_count"]
    layers = range(geometry["leading_dense_block_count"], geometry["block_count"] - geometry["nextn_predict_layers"])
    shapes = {"gate_proj": (n_ff, n_embd), "up_proj": (n_ff, n_embd), "down_proj": (n_embd, n_ff)}
    rng = np.random.default_rng(SEED)
    ck.mkdir(parents=True)
    shard = ck / "model00001-of-00001.safetensors"
    tensors, blobs, off = {}, [], 0

    def add(name: str, arr: np.ndarray, dtype: str) -> None:
        nonlocal off
        raw = arr.tobytes()
        blobs.append(raw)
        tensors[name] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
        off += len(raw)

    for layer in layers:
        for e in range(n_exp):
            p = f"model.language_model.layers.{layer}.mlp.experts.{e}"
            for role, (rows, cols) in shapes.items():
                add(f"{p}.{role}.weight", rng.integers(0, 256, (rows, cols // 2), dtype=np.uint8), "U8")
                # 8..119 keeps every scale a positive UE4M3: no sign bit, never the NaN code 0x7F.
                add(f"{p}.{role}.weight_scale", rng.integers(8, 120, (rows, cols // 16), dtype=np.uint8), "F8_E4M3")
                add(f"{p}.{role}.weight_scale_2", np.array([0.01], dtype="<f4"), "F32")
    header = json.dumps(tensors).encode()
    pad = (-len(header)) % 8
    with shard.open("wb") as f:
        f.write(struct.pack("<Q", len(header) + pad))
        f.write(header + b" " * pad)
        for raw in blobs:
            f.write(raw)
    (ck / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": off}, "weight_map": {k: shard.name for k in tensors}}, indent=1))
    return len(tensors)


# Gate/up and down in half-bits per weight. Each routed layer has a different expert size.
EXL3_RATES = ((4, 7), (5, 6))
EXL3_TEMPLATE = "{{ 'custom-glm5next-template' }}\n"


def build_exl3(base: Path, td_p: Path) -> Path:
    """Convert a nonzero mixed-rate checkpoint for the tiny pack and the grouped forward test."""
    import exl3 as X

    geo = json.loads(ModelFile(str(base)).read("meta"))["geometry"]
    embd, ff = geo["embedding_length"], geo["expert_feed_forward_length"]
    layers = range(geo["leading_dense_block_count"], geo["block_count"] - geo["nextn_predict_layers"])
    if len(layers) != len(EXL3_RATES):
        raise ValueError("the tiny pack needs one EXL3 bitrate pair per routed layer")
    ck = td_p / "exl3"
    ck.mkdir()
    shard = ck / "model-00001-of-00001.safetensors"
    tensors, blobs, off = {}, [], 0

    def add(name: str, arr: np.ndarray, dtype: str) -> None:
        nonlocal off
        raw = arr.tobytes()
        blobs.append(raw)
        tensors[name] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
        off += len(raw)

    rng = np.random.default_rng(SEED)
    for layer, (gu, down) in zip(layers, EXL3_RATES):
        for e in range(geo["expert_count"]):
            for role, k, n, rate in (("gate_proj", embd, ff, gu), ("up_proj", embd, ff, gu), ("down_proj", ff, embd, down)):
                p = f"model.language_model.layers.{layer}.mlp.experts.{e}.{role}."
                shape = (k // 16, n // 16, 8 * rate)
                add(p + "trellis", rng.integers(1, 65536, shape, dtype="<u2"), "I16")
                # Exercise both signs of the Hadamard vectors and scale by inverse sqrt(fan-in).
                su = rng.choice([-1., 1.], k) * rng.uniform(0.8, 1.2, k)
                sv = rng.choice([-1., 1.], n) * rng.uniform(0.8, 1.2, n)
                add(p + "suh", su.astype("<f2"), "F16")
                add(p + "svh", (sv / np.sqrt(k)).astype("<f2"), "F16")
                add(p + "mul1", np.array(X.MUL1_MULT, dtype="<u4"), "I32")
    hdr = json.dumps(tensors).encode()
    pad = (-len(hdr)) % 8
    with shard.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr) + pad))
        f.write(hdr + b" " * pad)
        for raw in blobs:
            f.write(raw)
    (ck / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": off}, "weight_map": {k: shard.name for k in tensors}}))
    tpl_path = td_p / "custom.jinja"
    tpl_path.write_text(EXL3_TEMPLATE, encoding="utf-8")
    out = td_p / "exl3.basalt"
    subprocess.run([sys.executable, str(HERE / "convert.py"), "--sections-from", str(base), "--exl3", str(ck),
                    "--chat-template", str(tpl_path), "--out", str(out)], cwd=ROOT, check=True)
    return out


def checkpoint_reader(path: Path):
    shard = path.read_bytes()
    hlen = int.from_bytes(shard[:8], "little")
    header = json.loads(shard[8:8 + hlen].rstrip())
    data = 8 + hlen

    def tensor(name, dtype, shape=None):
        o0, o1 = header[name]["data_offsets"]
        return np.frombuffer(shard[data + o0:data + o1], dtype=dtype).reshape(shape or header[name]["shape"])

    return tensor


class Glm5NextNvfp4CheckpointTest(unittest.TestCase):
    """The builder's output, measured against the checkpoint it was given."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory(prefix="basalt-glm5next-nvfp4-")
        cls.base = Path(cls.tmp.name) / "base.basalt"
        cls.out = Path(cls.tmp.name) / "nvfp4.basalt"
        # glm5next_tiny_pack.build() stubs convert.export_tokenizer for a geometry fixture's sake; the rest of the
        # suite runs in this process, so the real one comes back once the base pack exists.
        stubbed = convert.export_tokenizer
        glm5next_tiny_pack.build(str(cls.base))
        convert.export_tokenizer = stubbed
        cls.pack = ModelFile(str(cls.base))
        cls.meta = json.loads(cls.pack.read("meta"))
        geo = cls.meta["geometry"]
        cls.n_embd = geo["embedding_length"]
        cls.n_ff = geo["expert_feed_forward_length"]
        cls.n_exp = geo["expert_count"]
        cls.layers = list(range(geo["leading_dense_block_count"], geo["block_count"] - geo["nextn_predict_layers"]))
        cls.blob = 2 * cls.n_ff * G._nvfp4_row_bytes(cls.n_embd) + cls.n_embd * G._nvfp4_row_bytes(cls.n_ff) + 16

        cls.ck = Path(cls.tmp.name) / "checkpoint"
        cls.tensors = write_checkpoint(cls.ck, geo)
        # The command line docs/models/glm-5-3-flash.md gives, unchanged.
        cls.ran = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "convert" / "convert.py"),
             "--sections-from", str(cls.base), "--checkpoint", str(cls.ck), "--out", str(cls.out)],
            cwd=ROOT, capture_output=True, text=True)
        cls.new = ModelFile(str(cls.out)) if cls.out.exists() else None

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def expert(self, layer: int, e: int) -> tuple[bytes, list[float]]:
        """The blob the checkpoint describes: gate, up and down rows packed by the shared NVFP4 row writer, then the
        FP32 scale tail."""
        p = f"model.language_model.layers.{layer}.mlp.experts.{e}"
        tensor = checkpoint_reader(self.ck / "model00001-of-00001.safetensors")

        parts, tail = [], []
        for role, (rows, cols) in {"gate_proj": (self.n_ff, self.n_embd), "up_proj": (self.n_ff, self.n_embd),
                                   "down_proj": (self.n_embd, self.n_ff)}.items():
            parts.append(C.nvfp4_rows(tensor(f"{p}.{role}.weight", np.uint8, (rows, cols // 2)),
                                      tensor(f"{p}.{role}.weight_scale", np.uint8, (rows, cols // 16))).tobytes())
            tail.append(float(tensor(f"{p}.{role}.weight_scale_2", "<f4", (1,))[0]))
        return b"".join(parts) + np.array(tail + [0.0], dtype="<f4").tobytes(), tail

    def tmap(self, layer: int, e: int, **overrides):
        """A parsed-checkpoint map for one expert, as `_index_safetensors` returns it. `overrides` rewrites one
        tensor's (dtype, shape); an empty override drops it."""
        p = f"model.language_model.layers.{layer}.mlp.experts.{e}."
        shard = self.ck / "model00001-of-00001.safetensors"
        out = {}
        for role, (rows, cols) in {"gate_proj": (self.n_ff, self.n_embd), "up_proj": (self.n_ff, self.n_embd),
                                   "down_proj": (self.n_embd, self.n_ff)}.items():
            out[f"{p}{role}.weight"] = (shard, 0, "U8", (rows, cols // 2))
            out[f"{p}{role}.weight_scale"] = (shard, 0, "F8_E4M3", (rows, cols // 16))
            out[f"{p}{role}.weight_scale_2"] = (shard, 0, "F32", ())
        for key, value in overrides.items():
            if not value:
                out.pop(f"{p}{key}")
            else:
                out[f"{p}{key}"] = (shard, 0, *value)
        return out

    def test_expert_only_conversion_rejects_ignored_options(self):
        with tempfile.TemporaryDirectory() as td:
            build_exl3(self.base, Path(td))
            for source, args in (("--checkpoint", ["--dense-q8-0"]), ("--exl3", ["--dense-q8-0"]),
                                 ("--checkpoint", ["--mtp-dense", str(self.base)]),
                                 ("--checkpoint", ["--stream-shards"]), ("--exl3", ["--ngram-from-base"])):
                with self.subTest(source=source, option=args[0]):
                    ck = self.ck if source == "--checkpoint" else Path(td) / "exl3"
                    out = Path(td) / f"{source}{args[0]}.basalt"
                    ran = subprocess.run([sys.executable, str(HERE / "convert.py"), "--sections-from", str(self.base),
                                          source, str(ck), *args, "--out", str(out)], cwd=ROOT,
                                         capture_output=True, text=True)
                    self.assertNotEqual(ran.returncode, 0)
                    self.assertIn(args[0], ran.stderr)
                    self.assertFalse(out.exists())

    def test_documented_command_line_writes_the_pack(self):
        self.assertEqual(self.ran.returncode, 0, self.ran.stderr[-800:])
        self.assertIsNotNone(self.new, "no output pack")
        self.assertEqual(set(self.pack.names()), set(self.new.names()))

    def test_every_routed_layer_is_nvfp4_at_the_planned_size(self):
        layout = self.new.read("experts.layout").decode().splitlines()
        self.assertIn(f"n_expert {self.n_exp}, total {len(self.layers) * self.n_exp * self.blob}", layout[0])
        self.assertEqual(
            [line.split() for line in layout[1:]],
            [[str(layer), str(NVFP4), str(NVFP4), str(i * self.n_exp * self.blob), str(self.blob)]
             for i, layer in enumerate(self.layers)])
        self.assertEqual(len(self.new.read("experts")), len(self.layers) * self.n_exp * self.blob)

    def test_expert_rows_are_the_checkpoints_byte_for_byte(self):
        raw = self.new.read("experts")
        first = self.layers[0]
        for layer in self.layers:
            for e in (0, self.n_exp // 2, self.n_exp - 1):
                want, tail = self.expert(layer, e)
                at = ((layer - first) * self.n_exp + e) * self.blob
                got = raw[at:at + len(want)]
                self.assertEqual(got, want, f"layer {layer} expert {e}")
                self.assertEqual(np.frombuffer(got[len(got) - 16:], dtype="<f4").tolist(), tail + [0.0],
                                 f"layer {layer} expert {e}: the fp32 scale tail")

    def test_geometry_carries_over_and_the_drafter_keeps_the_base_pack(self):
        new_meta = json.loads(self.new.read("meta"))
        self.assertEqual(new_meta["geometry"], self.meta["geometry"])
        self.assertEqual(new_meta["arch"], "glm5next")
        self.assertEqual(new_meta["name"], "GLM-5.3-Flash NVFP4")
        # Every routed expert came from the checkpoint, so its shard is recorded beside BASE's own sources: a pack
        # cannot claim provenance from a checkpoint it never read, and BASE's records are kept, not replaced.
        self.assertEqual(
            new_meta["sources"],
            list(self.meta.get("sources", []))
            + [convert.source_record(self.ck / "model00001-of-00001.safetensors")])
        self.assertEqual(self.new.read("mtp/experts"), self.pack.read("mtp/experts"))
        self.assertEqual(self.new.read("mtp/experts.layout"), self.pack.read("mtp/experts.layout"))

    def test_a_well_formed_checkpoint_is_accepted(self):
        layer = self.layers[0]
        self.assertEqual(len(G._layer_entries(self.tmap(layer, 0), layer, 1, self.n_embd, self.n_ff)), 1)

    def test_guards_refuse_a_checkpoint_that_is_not_nvfp4(self):
        layer = self.layers[0]
        half = self.n_embd // 2
        cases = {
            "weight dtype F32": ({"gate_proj.weight": ("F32", (self.n_ff, half))}, "expected U8"),
            "weight not half-width": ({"gate_proj.weight": ("U8", (self.n_ff, self.n_embd))}, "expected U8"),
            "scale dtype F32": ({"gate_proj.weight_scale": ("F32", (self.n_ff, self.n_embd // 16))},
                                "expected F8_E4M3"),
            "scale one per 32 values": ({"gate_proj.weight_scale": ("F8_E4M3", (self.n_ff, self.n_embd // 32))},
                                        "expected F8_E4M3"),
            "scale_2 as F16": ({"gate_proj.weight_scale_2": ("F16", ())}, "expected F32"),
            "weight absent": ({"gate_proj.weight": ()}, "missing checkpoint tensor"),
        }
        for label, (overrides, want) in cases.items():
            with self.subTest(label):
                with self.assertRaises(ConvertError) as got:
                    G._layer_entries(self.tmap(layer, 0, **overrides), layer, 1, self.n_embd, self.n_ff)
                self.assertIn(want, str(got.exception))
                self.assertIn(f"layers.{layer}.mlp.experts.0.gate_proj", str(got.exception))

    def test_guards_refuse_a_missing_shard_or_a_width_the_format_cannot_pack(self):
        with self.assertRaises(ConvertError) as got:
            G._index_safetensors(self.ck.parent / "not-here", {"model00001-of-00001.safetensors"})
        self.assertIn("missing checkpoint shard", str(got.exception))
        for cols in (self.n_embd + 1, self.n_embd + 32):
            with self.subTest(cols):
                with self.assertRaises(ConvertError) as got:
                    G._nvfp4_row_bytes(cols)
                self.assertIn("divisible by 64", str(got.exception))

    def test_compressed_tensors_inverts_global_scale(self):
        layer = self.layers[0]
        with tempfile.TemporaryDirectory(prefix="basalt-glm5next-ct-") as td:
            ck = Path(td) / "ck"
            ck.mkdir()
            shard = ck / "model00001-of-00001.safetensors"
            rng = np.random.default_rng(11)
            tensors, blobs, off = {}, [], 0
            def add(name: str, arr: np.ndarray, dtype: str) -> None:
                nonlocal off
                raw = arr.tobytes()
                blobs.append(raw)
                tensors[name] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
                off += len(raw)
            p = f"model.language_model.layers.{layer}.mlp.experts.0"
            shapes = {"gate_proj": (self.n_ff, self.n_embd), "up_proj": (self.n_ff, self.n_embd),
                      "down_proj": (self.n_embd, self.n_ff)}
            gscales = {"gate_proj": 100.0, "up_proj": 200.0, "down_proj": 400.0}
            for role, (rows, cols) in shapes.items():
                add(f"{p}.{role}.weight_packed", rng.integers(0, 256, (rows, cols // 2), dtype=np.uint8), "U8")
                add(f"{p}.{role}.weight_scale", rng.integers(8, 120, (rows, cols // 16), dtype=np.uint8), "F8_E4M3")
                add(f"{p}.{role}.weight_global_scale", np.array([gscales[role]], dtype="<f4"), "F32")
            header = json.dumps(tensors).encode()
            pad = (-len(header)) % 8
            with shard.open("wb") as f:
                f.write(struct.pack("<Q", len(header) + pad))
                f.write(header + b" " * pad)
                for raw in blobs:
                    f.write(raw)
            tmap = G._index_safetensors(ck, {shard.name})
            entries = G._layer_entries(tmap, layer, 1, self.n_embd, self.n_ff)
            blob = C._expert_job((entries, 1))
            self.assertIsInstance(blob, bytes)
            tail = np.frombuffer(blob[-16:], dtype="<f4")
            np.testing.assert_allclose(tail[:3], [1.0 / 100.0, 1.0 / 200.0, 1.0 / 400.0], rtol=1e-6)
            self.assertEqual(tail[3], 0.0)

    def test_index_safetensors_refuses_truncated_extent_or_out_of_bounds(self):
        with tempfile.TemporaryDirectory(prefix="basalt-glm5next-badst-") as td:
            ck = Path(td)
            # Case 1: F16[128] with only 2 bytes of extent
            s1 = ck / "short_extent.safetensors"
            hdr = json.dumps({"suh": {"dtype": "F16", "shape": [128], "data_offsets": [0, 2]}}).encode()
            s1.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 256)
            with self.assertRaises(ConvertError) as got:
                G._index_safetensors(ck, {s1.name})
            self.assertIn("extent 2 B != expected 256 B", str(got.exception))
            # Case 2: data_offsets past EOF
            s2 = ck / "past_eof.safetensors"
            hdr2 = json.dumps({"suh": {"dtype": "F16", "shape": [128], "data_offsets": [0, 256]}}).encode()
            s2.write_bytes(struct.pack("<Q", len(hdr2)) + hdr2 + b"\x00" * 16)
            with self.assertRaises(ConvertError) as got:
                G._index_safetensors(ck, {s2.name})
            self.assertIn("out of bounds", str(got.exception))

    def test_index_safetensors_refuses_unknown_dtype(self):
        with tempfile.TemporaryDirectory(prefix="basalt-glm5next-baddtype-") as td:
            ck = Path(td)
            s = ck / "unknown_dtype.safetensors"
            hdr = json.dumps({"suh": {"dtype": "F8_E9M9", "shape": [4], "data_offsets": [0, 4]}}).encode()
            s.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 4)
            with self.assertRaises(ConvertError) as got:
                G._index_safetensors(ck, {s.name})
            self.assertIn("F8_E9M9", str(got.exception))
            self.assertIn("does not know the size of", str(got.exception))

    def test_layer_entries_refuse_a_non_singleton_global_scale(self):
        # _expert_job reads exactly one F32 from the scale tensor; an empty or multi-element
        # tensor would make it consume neighbouring bytes (or fail) instead of the scale.
        dummy = Path("x.safetensors")  # _layer_entries never opens the file
        p = "model.language_model.layers.0.mlp.experts.0"
        shapes = {"gate_proj": (self.n_ff, self.n_embd), "up_proj": (self.n_ff, self.n_embd),
                  "down_proj": (self.n_embd, self.n_ff)}

        def tmap_with(scale_shape):
            tmap = {}
            for role, (rows, cols) in shapes.items():
                tmap[f"{p}.{role}.weight_packed"] = (dummy, 0, "U8", (rows, cols // 2))
                tmap[f"{p}.{role}.weight_scale"] = (dummy, 0, "F8_E4M3", (rows, cols // 16))
                tmap[f"{p}.{role}.weight_global_scale"] = (dummy, 0, "F32", scale_shape)
            return tmap

        for bad in ((0,), (2,)):
            with self.assertRaises(ConvertError) as got:
                G._layer_entries(tmap_with(bad), 0, 1, self.n_embd, self.n_ff)
            self.assertIn("weight_global_scale", str(got.exception))
        self.assertEqual(len(G._layer_entries(tmap_with(()), 0, 1, self.n_embd, self.n_ff)), 1)

    def test_exl3_mixed_rate_layout_and_chat_template_override(self):
        with tempfile.TemporaryDirectory(prefix="basalt-glm5next-exl3-") as td:
            mf = ModelFile(str(build_exl3(self.base, Path(td))))
            self.assertEqual(mf.read("tokenizer/chat_template.jinja").decode("utf-8"), EXL3_TEMPLATE)
            meta = json.loads(mf.read("meta"))
            self.assertEqual(meta["gguf_kv"]["tokenizer.chat_template"], EXL3_TEMPLATE)
            self.assertEqual(meta["chat_template"]["from"], "custom.jinja")
            tensor = checkpoint_reader(Path(td) / "exl3" / "model-00001-of-00001.safetensors")
            raw = mf.read("experts")
            layout, offset = [], 0
            for layer, (gu, down) in zip(self.layers, EXL3_RATES):
                for e in range(self.n_exp):
                    tiles, vectors = [], []
                    for role in ("gate_proj", "up_proj", "down_proj"):
                        p = f"model.language_model.layers.{layer}.mlp.experts.{e}.{role}."
                        words = tensor(p + "trellis", "<u2")
                        # Each output tile owns all its input tiles, with words in checkpoint order.
                        tiles.extend(words[:, j, :].tobytes() for j in range(words.shape[1]))
                        vectors.extend(tensor(p + part, "<f2").tobytes() for part in ("suh", "svh"))
                    payload, tail = b"".join(tiles), b"".join(vectors)
                    if e == 0:
                        layout.append((layer, 160 + gu, 160 + down, offset, len(payload) + len(tail)))
                    with self.subTest(layer=layer, expert=e):
                        end = offset + len(payload)
                        self.assertEqual(raw[offset:end], payload, "output-major gate, up and down trellises")
                        self.assertEqual(raw[end:end + len(tail)], tail, "six fp16 vectors in projection order")
                    offset += len(payload) + len(tail)
            lines = mf.read("experts.layout").decode().splitlines()
            self.assertIn(f"n_expert {self.n_exp}, total {offset}", lines[0])
            self.assertEqual([tuple(map(int, line.split())) for line in lines[1:]], layout)
            self.assertEqual(len(raw), offset)


if __name__ == "__main__":
    unittest.main()
