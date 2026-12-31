"""A tiny synthetic hy_v4_flash GGUF converted end to end: sections, the expert layout (layer 0 is dense), the 3-D tensors, the
Engram section, the next-n block's mtp/* sections, the Hugging Face metadata, and tools/convert/verify_pack.py on the result."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import convert  # noqa: E402
import verify_pack  # noqa: E402
from arch.hy4flash import Hy4Flash  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import SECTION_ALIGN, ModelFile  # noqa: E402

N_EXPERT, N_BLOCKS, ROWS, WIDTH = 4, 4, 8, 96     # blocks 0 (dense), 1, 2 (MoE), 3 (next-n)
BLOCK = {"Q4_K": 144, "Q6_K": 210, "Q8_0": 34}
DOWN = {1: "Q6_K", 2: "Q4_K"}
TYPE_ID = {"Q4_K": 12, "Q6_K": 14}
P = "hy_v4_flash."
TEMPLATE = "{{ messages }}"


class Hy4FlashTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        rng = np.random.default_rng(3)
        g = GGUFWriter()
        g.add("general.architecture", "hy_v4_flash")
        g.add("general.name", "Huggingface")
        g.add(P + "block_count", N_BLOCKS, "u32")
        g.add(P + "embedding_length", 256, "u32")
        g.add(P + "vocab_size", 4, "u32")
        g.add(P + "expert_count", N_EXPERT, "u32")
        g.add(P + "nextn_predict_layers", 1, "u32")
        g.add(P + "attention.head_count", [2, 2, 4, 2], "array:u32")
        g.add(P + "embedding_length_per_layer_input", WIDTH, "u32")
        g.add(P + "ple.layers", [1, 11, 21, 31], "array:u32")
        g.add(P + "ple.ngram_size", 2, "u32")
        g.add(P + "ple.heads_per_ngram", 2, "u32")
        g.add(P + "ple.layer_multipliers", [7, 11, 13, 17], "array:u64")
        g.add(P + "ple.head_offsets", list(range(8)), "array:u64")
        g.add(P + "ple.head_vocab_sizes", [1] * 8, "array:u64")
        g.add(P + "engram.pad_token_id", 2, "u32")
        g.add(P + "engram.token_map", [0, 1, 2, 3], "array:u32")
        g.add("tokenizer.ggml.tokens", ["a", "b", "c", "d"])
        g.add("tokenizer.chat_template", TEMPLATE)
        self.raw = {}

        def raw(name, shape, ty, n_blocks=None):
            """n_blocks blocks of a quantized type, or one value per element for BF16 and F8_E4M3_RAW (n_blocks = values)."""
            if ty in ("BF16", "F8_E4M3_RAW"):
                n = n_blocks if n_blocks is not None else int(np.prod(shape))
                data = rng.bytes(n * (2 if ty == "BF16" else 1))
            else:
                data = rng.bytes(BLOCK[ty] * n_blocks)
            self.raw[name] = data
            g.add_raw(name, shape, ty, data)

        g.add_f32("output_norm.weight", rng.standard_normal(8))
        raw("token_embd.weight", [256, 3], "Q8_0", 24)
        raw("output.weight", [8, 4], "BF16")
        raw("per_layer_token_embd.weight", [WIDTH, ROWS], "F8_E4M3_RAW")
        for l in range(N_BLOCKS):
            g.add_f32(f"blk.{l}.attn_norm.weight", rng.standard_normal(8))
            if l == 0:
                raw("blk.0.ffn_gate.weight", [256, 2], "Q8_0", 16)
            else:
                g.add_f32(f"blk.{l}.ffn_gate_inp.weight", rng.standard_normal((8, N_EXPERT)))
            if l < N_BLOCKS - 1:
                raw(f"blk.{l}.attn_k_b.weight", [64, 2, 2], "Q8_0", 8)
            else:       # the next-n block is BF16
                raw(f"blk.{l}.attn_k_b.weight", [64, 2, 2], "BF16")
                raw(f"blk.{l}.nextn.eh_proj.weight", [16, 4], "BF16")
            for role in ("gate", "up", "down"):
                if l == 0:
                    continue
                ty = "BF16" if l == N_BLOCKS - 1 else DOWN[l] if role == "down" else "Q4_K"
                if ty == "BF16":
                    raw(f"blk.{l}.ffn_{role}_exps.weight", [256, 2, N_EXPERT], ty, 512 * N_EXPERT)
                else:
                    raw(f"blk.{l}.ffn_{role}_exps.weight", [256, 2, N_EXPERT], ty, 2 * N_EXPERT)
        self.gguf = g.write(self.t / "hy-00001-of-00001.gguf")
        self.hf = self.t / "hf"
        self.hf.mkdir()
        (self.hf / "LICENSE").write_text("Tencent Hy License, Version 1.0\n")
        rp = {"mrope_interleaved": True, "mrope_section": [12, 10, 10], "rope_type": "default"}
        (self.hf / "config.json").write_text(json.dumps({"model_type": "hy_v4_flash", "text_config": {
            "rope_parameters": {"sliding_attention": rp, "deepseek_sparse_attention": rp}}}))
        self._orig = convert.export_tokenizer

        def tokenizer_files(first, out_dir):
            d = Path(out_dir) / "tokenizer"
            d.mkdir(parents=True, exist_ok=True)
            (d / "vocab.json").write_text(json.dumps({"a": 0, "b": 1, "c": 2, "d": 3}))
            (d / "merges.txt").write_text("")
            (d / "token_type.json").write_text("[1,1,1,1]")
            (d / "tokenizer.json").write_text("{}")
            (d / "chat_template.jinja").write_text(TEMPLATE)
            return sorted(d.iterdir())
        convert.export_tokenizer = tokenizer_files

    def tearDown(self):
        convert.export_tokenizer = self._orig
        self.tmp.cleanup()

    def args(self, **kw):
        d = dict(gguf=[str(self.gguf)], mmproj=None, out=str(self.t / "out.basalt"), mtp_source=None, mtp_dense=None,
                 draft_vocab=None, name="Tiny", compat_bf16=False, no_vision=False, force=False, sections_from=None,
                 hf_dir=str(self.hf))
        d.update(kw)
        return type("A", (), d)()

    def build(self):
        convert.convert(self.args())
        return ModelFile(str(self.t / "out.basalt"))

    def test_hy41_pack_name(self):
        from gguf_reader import GGUFFile
        arch = Hy4Flash()
        quantized = GGUFFile(self.gguf)
        self.assertTrue(arch.is_hy41(quantized, "Hy4.1-flash Q4_K_M"))
        self.assertFalse(arch.is_hy41(quantized, None) or arch.is_bf16([quantized]))
        self.assertEqual(arch.default_name("Hy4.1-flash-Q4_K_M-00001-of-00004.gguf", {}), "Hy4.1-flash Q4_K_M")
        self.assertEqual(arch.default_name("model.gguf", {"general.name": "Hy4.1 Flash"}), "Hy4.1-flash")
        self.assertEqual(arch.default_name("Hy4-flash-Q4_K_M.gguf", {}), "Hy4-flash Q4_K_M")

    def test_q5_0_engram_preserves_storage_geometry(self):
        from types import SimpleNamespace
        from gguf_reader import GGUFFile
        kv = GGUFFile(self.gguf).metadata
        own = {"per_layer_token_embd.weight": SimpleNamespace(
            type_id=6, type_name="Q5_0", shape=[WIDTH, ROWS])}
        arch = Hy4Flash()
        arch.check(kv, own)
        e = arch.meta_extra(kv, [], own)["engram"]
        self.assertEqual((e["type"], e["type_id"], e["row_values"], e["row_bytes"], e["bytes"]),
                         ("Q5_0", 6, WIDTH, 66, ROWS * 66))

    def test_target_only_quantized_gguf_needs_no_nextn(self):
        from types import SimpleNamespace
        from gguf_reader import GGUFFile
        kv = dict(GGUFFile(self.gguf).metadata)
        kv.pop(P + "nextn_predict_layers")
        own = {"per_layer_token_embd.weight": SimpleNamespace(
            type_id=43, type_name="F8_E4M3_RAW", shape=[WIDTH, ROWS])}
        arch = Hy4Flash()
        arch.check(kv, own)
        self.assertEqual(arch.mtp_layers(kv), [])

    def test_q5_0_target_only_pack_is_byte_exact(self):
        self._target_only_pack_is_byte_exact("Q5_0", 66)

    def test_q8_0_target_only_pack_is_byte_exact(self):
        self._target_only_pack_is_byte_exact("Q8_0", 102)

    def _target_only_pack_is_byte_exact(self, codec, row_bytes):
        from gguf_reader import GGUFFile
        source = GGUFFile(self.gguf)
        raw = self.gguf.read_bytes()
        writer = GGUFWriter()
        for k, value in source.metadata.items():
            if k == P + "nextn_predict_layers":
                continue
            if k == P + "block_count":
                value = N_BLOCKS - 1
            if isinstance(value, int):
                writer.add(k, value, "u32")
            elif isinstance(value, list) and value and isinstance(value[0], int):
                ty = "array:u64" if any(k.endswith(s) for s in ("multipliers", "offsets", "sizes")) else "array:u32"
                writer.add(k, value, ty)
            else:
                writer.add(k, value)
        engram = bytes(range(row_bytes)) * ROWS
        for t in source.tensors:
            if t.name.startswith("blk.3."):
                continue
            shape = list(t.shape)
            while len(shape) > 2 and shape[-1] == 1:
                shape.pop()
            if t.name == "per_layer_token_embd.weight":
                writer.add_raw(t.name, shape, codec, engram)
            else:
                start = source.data_start + t.offset
                writer.add_raw(t.name, shape, t.type_name, raw[start:start + t.expected_bytes()])
        path = writer.write(self.t / "hy-target-q5.gguf")
        convert.convert(self.args(gguf=[str(path)]))
        pack = ModelFile(str(self.t / "out.basalt"))
        self.assertEqual(pack.read("engram"), engram)
        meta = json.loads(pack.read("meta"))
        self.assertIsNone(meta["mtp"])
        self.assertIsNone(meta["dfly2"])
        self.assertFalse(any(name.startswith("mtp/") for name in pack.names()))
        self.assertEqual(meta["engram"]["row_bytes"], row_bytes)
        self.assertTrue(verify_pack.verify(str(self.t / "out.basalt"), str(path)))

    def test_q5_0_engram_rejects_partial_blocks(self):
        from types import SimpleNamespace
        from gguf_reader import GGUFFile
        from model_sections import ConvertError
        kv = dict(GGUFFile(self.gguf).metadata)
        kv[P + "embedding_length_per_layer_input"] = 95
        own = {"per_layer_token_embd.weight": SimpleNamespace(type_id=6, type_name="Q5_0", shape=[95, ROWS])}
        with self.assertRaises(ConvertError):
            Hy4Flash().check(kv, own)

    def test_mixed_expert_codec_matrix_is_byte_exact(self):
        from gguf_reader import GGUFFile, BLOCK_GEOMETRY, GGML_TYPES
        source = GGUFFile(self.gguf)
        raw = self.gguf.read_bytes()
        formats = (16, 21, 22, 23, 13, 14)
        for gate in formats:
            for up in formats:
                with self.subTest(gate=gate, up=up):
                    writer = GGUFWriter()
                    for key, value in source.metadata.items():
                        if isinstance(value, int):
                            writer.add(key, value, "u32")
                        elif isinstance(value, list) and value and isinstance(value[0], int):
                            ty = "array:u64" if any(key.endswith(x) for x in ("multipliers", "offsets", "sizes")) else "array:u32"
                            writer.add(key, value, ty)
                        else:
                            writer.add(key, value)
                    expected = {}
                    for tensor in source.tensors:
                        shape = list(tensor.shape)
                        while len(shape) > 2 and shape[-1] == 1:
                            shape.pop()
                        start = source.data_start + tensor.offset
                        data = raw[start:start + tensor.expected_bytes()]
                        codec = tensor.type_name
                        if tensor.name.startswith("blk.1.") and tensor.name.endswith("_exps.weight"):
                            role = tensor.name.split(".")[2]
                            type_id = {"ffn_gate_exps": gate, "ffn_up_exps": up, "ffn_down_exps": 23}[role]
                            codec = GGML_TYPES[type_id]
                            block, size = BLOCK_GEOMETRY[codec]
                            count = tensor.elements // block * size
                            data = bytes([type_id]) * count
                            expected[role] = data
                        writer.add_raw(tensor.name, shape, codec, data)
                    path = writer.write(self.t / "matrix.gguf")
                    (self.t / "out.basalt").unlink(missing_ok=True)
                    convert.convert(self.args(gguf=[str(path)]))
                    pack = ModelFile(str(self.t / "out.basalt"))
                    row = next(line.split() for line in pack.read("experts.layout").decode().splitlines()
                               if line.startswith("1 "))
                    self.assertEqual((int(row[1]), int(row[2]), int(row[5]) if len(row) > 5 else int(row[1])), (gate, 23, up))
                    blob = b"".join(expected[role][e * (len(expected[role]) // N_EXPERT):
                                                (e + 1) * (len(expected[role]) // N_EXPERT)]
                                    for e in range(N_EXPERT)
                                    for role in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"))
                    offset = int(row[3])
                    self.assertEqual(pack.read("experts")[offset:offset + len(blob)], blob)
                    self.assertTrue(verify_pack.verify(str(self.t / "out.basalt"), str(path)))

    def test_sections_and_meta(self):
        m = self.build()
        self.assertEqual(set(m.names()), {
            "tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/token_type.json", "tokenizer/tokenizer.json",
            "tokenizer/chat_template.jinja", "dense", "dense.index", "experts", "experts.layout", "gguf", "engram",
            "mtp/dense", "mtp/dense.index", "mtp/experts", "mtp/experts.layout", "meta"})
        for n in m.names():
            self.assertTrue(m.verify(n), n)
            self.assertEqual(m.section(n)[0] % SECTION_ALIGN, 0, n)
        meta = json.loads(m.read("meta"))
        self.assertEqual(meta["arch"], "hy4flash")
        self.assertEqual(meta["license"]["text"], "Tencent Hy License, Version 1.0\n")
        self.assertEqual(meta["rope"], {"mrope_section": [12, 10, 10], "interleaved": True})
        self.assertEqual(meta["geometry"]["expert_count"], N_EXPERT)
        self.assertNotIn("ple.layers", meta["geometry"])
        self.assertIsNone(meta["vision"])
        self.assertIsNone(meta["dfly2"])
        e = meta["engram"]
        self.assertEqual((e["type"], e["type_id"], e["rows"], e["row_bytes"], e["bytes"]), ("F8_E4M3_RAW", 43, ROWS, WIDTH, ROWS * WIDTH))
        self.assertEqual(e["ple.layers"], [1, 11, 21, 31])
        self.assertEqual(meta["mtp"]["layers"], [3])
        self.assertEqual(m.read("engram"), self.raw["per_layer_token_embd.weight"])

    def test_experts_layout_lists_the_moe_layers_only(self):
        m = self.build()
        lines = m.read("experts.layout").decode().splitlines()[1:]
        out, off = m.read("experts"), 0
        self.assertEqual(len(lines), 2)
        for line, l in zip(lines, (1, 2)):
            per = {r: BLOCK["Q6_K" if (r == "down" and l == 1) else "Q4_K"] * 2 for r in ("gate", "up", "down")}
            blob = sum(per.values())
            self.assertEqual(line, f"{l} 12 {TYPE_ID[DOWN[l]]} {off} {blob}")
            for e in range(N_EXPERT):
                want = b"".join(self.raw[f"blk.{l}.ffn_{r}_exps.weight"][e * per[r]:(e + 1) * per[r]] for r in ("gate", "up", "down"))
                self.assertEqual(out[off + e * blob:off + (e + 1) * blob], want, (l, e))
            off += blob * N_EXPERT
        self.assertEqual(off, len(out))

    def test_mtp_block_has_its_own_sections(self):
        m = self.build()
        idx = m.read("dense.index").decode()
        self.assertNotIn("blk.3.", idx)
        mi = m.read("mtp/dense.index").decode()
        self.assertIn("blk.3.nextn.eh_proj.weight", mi)
        self.assertNotIn("blk.1.", mi)
        lines = m.read("mtp/experts.layout").decode().splitlines()[1:]
        blob = sum(len(self.raw[f"blk.3.ffn_{r}_exps.weight"]) // N_EXPERT for r in ("gate", "up", "down"))
        self.assertEqual(lines, [f"3 30 30 0 {blob}"])
        self.assertEqual(len(m.read("mtp/experts")), blob * N_EXPERT)
        meta = json.loads(m.read("meta"))
        self.assertEqual(meta["mtp"]["dense_shapes"]["blk.3.attn_k_b.weight"], [64, 2, 2])

    def test_three_dimensional_native_tensor_flattens_in_the_index_only(self):
        m = self.build()
        meta = json.loads(m.read("meta"))
        t = meta["tensors"]["blk.1.attn_k_b.weight"]
        self.assertEqual(t["shape"], [64, 2, 2])
        gg = m.read("gguf")
        self.assertEqual(gg[t["offset"]:t["offset"] + t["bytes"]], self.raw["blk.1.attn_k_b.weight"])
        row = next(x for x in m.read("dense.index").decode().splitlines() if x.startswith("blk.1.attn_k_b.weight "))
        self.assertEqual(row.split()[7:9], ["64", "4"])

    def test_verify_agrees_and_catches_a_flipped_byte(self):
        m = self.build()
        pack = self.t / "out.basalt"
        self.assertTrue(verify_pack.verify(str(pack), str(self.gguf)))
        off, _ = m.section("experts")
        with open(pack, "r+b") as f:
            f.seek(off + 5)
            b = f.read(1)
            f.seek(off + 5)
            f.write(bytes([b[0] ^ 1]))
        self.assertFalse(verify_pack.verify(str(pack), str(self.gguf)))

    def test_hf_dir_is_needed_and_the_wrong_side_inputs_are_refused(self):
        with self.assertRaises(SystemExit):
            convert.convert(self.args(hf_dir=None))
        # --mmproj is the vision projector (vision/mmproj), accepted for this arch; a file that is not a projector GGUF is refused
        notgguf = self.t / "not-a-projector.gguf"
        notgguf.write_bytes(b"not a gguf")
        with self.assertRaises(SystemExit):
            convert.convert(self.args(mmproj=str(notgguf)))
        with self.assertRaises(SystemExit):
            convert.convert(self.args(draft_vocab=str(self.gguf)))

    def test_dry_run_writes_nothing(self):
        convert.convert(self.args(dry_run=True))
        self.assertFalse((self.t / "out.basalt").exists())
        self.assertFalse((self.t / "out.basalt.partial").exists())

    def test_mmproj_preserves_meta_vision_and_license_quantized_by(self):
        from gguf_reader import GGUFFile
        g0 = GGUFFile(self.gguf)
        raw = self.gguf.read_bytes()
        gw = GGUFWriter()
        for k, v in g0.metadata.items():
            if isinstance(v, int) and not isinstance(v, bool):
                gw.add(k, v, "u32")
            elif isinstance(v, list) and v and isinstance(v[0], int):
                ty = "array:u64" if any(k.endswith(s) for s in ("multipliers", "offsets", "sizes")) else "array:u32"
                gw.add(k, v, ty)
            else:
                gw.add(k, v)
        gw.add("general.quantized_by", "Someone")
        for t in g0.tensors:
            nb = t.expected_bytes()
            gw.add_raw(t.name, t.shape, t.type_name, raw[g0.data_start + t.offset:g0.data_start + t.offset + nb])
        q_gguf = gw.write(self.t / "hy-qby.gguf")
        mmproj = self.t / "mmproj.gguf"
        mmproj.write_bytes(b"GGUF" + b"\0" * 16 + b"hy_v4_flash" + b"\0" * 100)
        convert.convert(self.args(gguf=[str(q_gguf)], mmproj=str(mmproj)))
        m = ModelFile(str(self.t / "out.basalt"))
        meta = json.loads(m.read("meta"))
        self.assertEqual(meta["vision"]["mmproj"], "vision/mmproj")
        self.assertEqual(meta["vision"]["mmproj_bytes"], mmproj.stat().st_size)
        self.assertEqual(meta["license"]["quantized_by"], "Someone")
        self.assertEqual(meta["license"]["text"], "Tencent Hy License, Version 1.0\n")

    def test_sections_from_copies_dfly_avoids_duplicate_mtp_and_supports_dry_run(self):
        import dfly_attach
        # Add dfly config keys to hf config.json and attach a valid dfly drafter to a base pack with vision/mmproj.
        cfg = json.loads((self.hf / "config.json").read_text())
        cfg.update({"dfly_num_hidden_layers": 2, "dfly_mask_token_id": 1,
                    "dfly_target_kv_layers": [1, 2], "dfly_target_index_layer": [1, 2]})
        (self.hf / "config.json").write_text(json.dumps(cfg))
        mmproj = self.t / "mmproj.gguf"
        mmproj.write_bytes(b"GGUF" + b"\0" * 16 + b"hy_v4_flash" + b"\0" * 100)
        base_path = self.t / "base.basalt"
        convert.convert(self.args(mmproj=str(mmproj), out=str(base_path)))
        dfly = self.t / "dfly.safetensors"
        names = [dfly_attach.PREFIX + n for n in sorted(dfly_attach.wanted(2))]
        head = {n: {"dtype": "BF16", "shape": [2], "data_offsets": [4 * i, 4 * i + 4]} for i, n in enumerate(names)}
        hj = json.dumps(head).encode()
        dfly.write_bytes(len(hj).to_bytes(8, "little") + hj + b"\1\2\3\4" * len(names))
        dfly_attach.add_dfly(type("A", (), dict(into=str(base_path), dfly=str(dfly),
                                                undo_dir=str(self.t / "undo"), roll_back=False))())

        # --sections-from --dry-run must succeed cleanly and write nothing.
        new_path = self.t / "new.basalt"
        convert.convert(self.args(sections_from=str(base_path), out=str(new_path), dry_run=True))
        self.assertFalse(new_path.exists())

        # Real --sections-from must copy dfly and vision without duplicating mtp/dense.
        convert.convert(self.args(sections_from=str(base_path), out=str(new_path)))
        base_m, new_m = ModelFile(str(base_path)), ModelFile(str(new_path))
        self.assertIn("dfly", new_m.names())
        self.assertEqual(new_m.read("dfly"), dfly.read_bytes())
        self.assertEqual(new_m.read("vision/mmproj"), mmproj.read_bytes())
        base_meta, new_meta = json.loads(base_m.read("meta")), json.loads(new_m.read("meta"))
        self.assertEqual(new_meta["dfly2"], base_meta["dfly2"])
        self.assertEqual(new_meta["vision"], base_meta["vision"])
        self.assertEqual(set(new_meta["sections_from"]["copied"]), {"vision/mmproj", "dfly"})
        for sec in new_m.names():
            self.assertTrue(new_m.verify(sec), sec)


if __name__ == "__main__":
    unittest.main()
