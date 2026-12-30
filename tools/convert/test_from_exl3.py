"""End-to-end EXL3 conversion with synthetic experts and a real pack writer."""
import contextlib
import io
import json
import multiprocessing
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import exl3_checkpoint as E  # noqa: E402
import convert  # noqa: E402
import model_sections as S  # noqa: E402
from model_file import TENSOR_ALIGN, ModelFile, ModelWriter  # noqa: E402
from exl3_ngram_fixture import NG_KV, NG_ROWS, make_ngram  # noqa: E402


class FakeInfo:
    def __init__(self, type_name, type_id, ne, nbytes, fill):
        self.type_name, self.type_id, self.ne, self.nbytes, self.fill, self.how = type_name, type_id, ne, nbytes, fill, "id"

    def expected_bytes(self):
        return self.nbytes


# two dense tensors, one streamed (Q8_0 rows) and one held in memory (F16)
DENSE = {"token_embd.weight": FakeInfo("Q8_0", 8, [32, 4], 4 * 34, 0x51), "blk.0.attn_norm.weight": FakeInfo("F16", 1, [4, 2], 16, 0x16)}


class FakeCheckpoint:
    def __init__(self, d):
        self.dir = Path(d)
        self.shards = [self.dir / "model-00001-of-00001.safetensors"]
        self.quant = {"bits": 3.68, "codebook": "mul1"}


class FakeExperts:
    n_expert, n_layers, h, ff, total = 3, 2, 256, 128, 100

    def __init__(self, ck):
        pass

    def chunks(self, pool):
        return [b"E" * 60, b"E" * 40]

    def layout_text(self):
        return b"# experts (n_expert 3)\nlayer 0\nlayer 1\n"

    def bitrates(self):
        return {}


class FakeDense:
    rounded: dict = {}

    def __init__(self, ck, q6k):
        self.tensors = DENSE

    def chunks(self, name, pool):
        n = DENSE[name].nbytes
        return [bytes([DENSE[name].fill]) * (n // 2), bytes([DENSE[name].fill]) * (n - n // 2)]

    def bytes(self, name):
        return np.frombuffer(bytes([DENSE[name].fill]) * DENSE[name].nbytes, dtype=np.uint8)

    def source_types(self):
        return {}


class FakeDensePool:
    def __init__(self, model, compat):
        pass

    def chunks(self):
        return [b"D" * 50]

    def index_text(self):
        return b"# dense index v3\n"


BASE_ROW_BYTES = 170   # a Q8_0 row of 160 values
MTP_MIX = "attn_hyper_connection.input_mix_weight_down.weight"   # an MTP layer's hyper-connection matrix
MTP_NORM = "attn_hyper_connection.hc_norm.weight"
NG_ENTRY = {"type": "Q8_0", "type_id": 8, "shape": [160, NG_ROWS], "bytes": NG_ROWS * BASE_ROW_BYTES}


class FromExl3Test(unittest.TestCase):
    """convert.from_exl3 on fakes of the checkpoint's experts and dense tensors (those have their own tests) and a real
    BASE pack, n-gram file and pack writer: what is untested is the experts and dense sections' bytes and the hc8 section."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        self.ck = self.t / "ck"
        self.ck.mkdir()
        (self.ck / "config.json").write_text("{}")
        self.rng = np.random.default_rng(3)

    def tearDown(self):
        self.tmp.cleanup()

    def base(self, name="base.basalt", table=None, bias=None, extra=None, gguf_kv=None, hc_fp8=False, one_copy=False,
             mtp_index=(), index=None):
        """A BASE pack with the fake dense tensors, a table (bytes, tensor entry) and, if given, a head bias. `hc_fp8` adds
        dense_i8, head_i8 and hc_fp8 (blk.0.attn_norm.weight and the MTP layer's matrix) and an MTP layer whose
        mtp/dense.index names `mtp_index`; `one_copy` makes it a --one-copy pack, its fake dense tensors only in a
        dense.index row (token_embd.weight) or hc_fp8. `index` is more dense.index rows, name -> the shape they give."""
        table = table or (self.rng.integers(0, 256, NG_ROWS * BASE_ROW_BYTES, dtype=np.uint8).tobytes(), NG_ENTRY)
        parts = [bytes([i.fill]) * i.nbytes for i in DENSE.values()]
        names = list(DENSE)
        if bias is not None:
            parts.append(bias)
            names.append(E.NGRAM_BIAS_NAME)
        parts.append(table[0])
        names.append(E.NGRAM_NAME)
        path = self.t / name
        w = ModelWriter(str(path))
        w.add_bytes("experts", b"X" * 10)
        w.add_bytes("experts.layout", b"# experts (n_expert 3)\nlayer 0\nlayer 1\n")
        w.add_bytes("tokenizer", b"tokens")
        w.add_bytes("dense", b"Y" * 10)
        rows = {**({"token_embd.weight": DENSE["token_embd.weight"].ne} if one_copy else {}), **(index or {})}
        w.add_bytes("dense.index", ("# dense index v3\n" + "".join(f"{n} 0 0 0 0 0 0 {ne[0]} {ne[1]} 8 0 32" + " 0" * 7 + "\n"
                                                                    for n, ne in rows.items())).encode())
        offs = dict(zip(names, w.add_parts("gguf", parts, TENSOR_ALIGN)))
        w.add_bytes("hc8", b"h")
        extra_meta = {}
        if hc_fp8 or one_copy:
            for n, b in (("dense_i8", b"8"), ("head_i8", b"H"), ("hc_fp8", b"F"), ("mtp/dense", b"M"), ("mtp/experts", b"X"),
                         ("mtp/draft_vocab", b"V")):
                w.add_bytes(n, b)
            w.add_bytes("mtp/dense.index", "".join(f"{n} bf16 1 8 0 16\n" for n in mtp_index).encode())
            norm = DENSE["blk.0.attn_norm.weight"].ne
            extra_meta = {"dense_i8": {"tensors": {}}, "head_i8": {"in": 32}, "mtp": {"from": "checkpoint mtp.*"},
                          "hc_fp8": {"tensors": {"blk.0.attn_norm.weight": {"rows": norm[1], "cols": norm[0]},
                                                 "mtp." + MTP_MIX: {"rows": 2, "cols": 4}}}}
        tensors = {n: {"type": i.type_name, "type_id": i.type_id, "shape": i.ne, "bytes": i.nbytes, "offset": offs[n]}
                   for n, i in DENSE.items() if not one_copy}
        tensors[E.NGRAM_NAME] = {**table[1], "offset": offs[E.NGRAM_NAME]}
        if bias is not None:
            tensors[E.NGRAM_BIAS_NAME] = {"type": "F16", "type_id": 1, "shape": [160, 16], "bytes": len(bias),
                                          "offset": offs[E.NGRAM_BIAS_NAME]}
        if extra:   # a tensor the checkpoint has no counterpart of
            tensors[extra] = tensors[E.NGRAM_NAME]
        kv = {**NG_KV, "m.embedding_length": 256, "m.expert_feed_forward_length": 128, **(gguf_kv or {})}
        w.add_bytes("meta", json.dumps({"format": 2, "name": "base", "gguf_kv": kv, "tensors": tensors, **extra_meta}).encode())
        w.close()
        return path

    def convert(self, base, out="out.basalt", ngram_from_base=False, ngram=True, force=True):
        if ngram is not True:   # a checkpoint without the n-gram file
            (self.ck / E.NGRAM_FILE).unlink(missing_ok=True)
        (self.ck / "model-00001-of-00001.safetensors").write_bytes(b"shard")
        a = types.SimpleNamespace(out=str(self.t / out), sections_from=str(base), exl3=str(self.ck), force=force, dense_q8_0=False,
                                  ngram_from_base=ngram_from_base, chat_template=None, name=None, workers=1)
        with contextlib.ExitStack() as st:
            for obj, attr, val in ((E, "Exl3Checkpoint", FakeCheckpoint), (E, "Exl3Experts", FakeExperts),
                                   (E, "Exl3Dense", FakeDense), (E, "check_config", lambda ck, kv: None),
                                   (E, "check_vocabulary", lambda d, kv: None), (S, "Dense", FakeDensePool),
                                   (multiprocessing, "Pool", lambda n: contextlib.nullcontext()),
                                   (convert.Job, "hc8", lambda self: self.w.add_bytes("hc8", b"h"))):
                st.enter_context(mock.patch.object(obj, attr, val))
            with contextlib.redirect_stdout(io.StringIO()) as log:
                convert.from_exl3(a)
        return self.t / out, log.getvalue()

    def read(self, out):
        m = ModelFile(str(out))
        meta = json.loads(m.read("meta"))
        g = m.read("gguf")
        return meta, lambda n: g[meta["tensors"][n]["offset"]:meta["tensors"][n]["offset"] + meta["tensors"][n]["bytes"]]

    def test_exl3_preserves_another_writers_stage(self):
        base = self.base()
        other = self.t / "out.basalt.partial"
        other.write_bytes(b"another writer")
        self.convert(base, ngram=False, force=False)
        self.assertEqual(other.read_bytes(), b"another writer")

    def test_exl3_refuses_a_destination_claimed_while_writing(self):
        base = self.base()
        out = self.t / "out.basalt"
        close = ModelWriter.close

        def claim(writer):
            close(writer)
            out.write_bytes(b"already published")

        with mock.patch.object(ModelWriter, "close", claim), self.assertRaisesRegex(SystemExit, "exists"):
            self.convert(base, ngram=False, force=False)
        self.assertEqual(out.read_bytes(), b"already published")
        self.assertFalse(list(self.t.glob("*.partial")))

    def test_the_checkpoints_table_follows_its_bias_after_the_dense_tensors(self):
        rows, bias = make_ngram(self.ck / E.NGRAM_FILE, k=3)
        base = self.base()
        out, log = self.convert(base)
        self.assertIn("n-gram table: ngram_embedding.safetensors of the checkpoint, EXL3 rows of 3 bits per value", log)
        meta, tensor = self.read(out)
        t = meta["tensors"]
        self.assertEqual(list(t), list(DENSE) + [E.NGRAM_BIAS_NAME, E.NGRAM_NAME])
        self.assertEqual({k: t[E.NGRAM_BIAS_NAME][k] for k in ("type", "type_id", "shape", "bytes")},
                         {"type": "F16", "type_id": 1, "shape": [160, 16], "bytes": 5120})
        self.assertEqual({k: t[E.NGRAM_NAME][k] for k in ("type", "type_id", "shape", "bytes")},
                         {"type": "EXL3R_3", "type_id": 183, "shape": [160, NG_ROWS], "bytes": NG_ROWS * 62})
        offsets = [t[n]["offset"] for n in t]
        self.assertEqual(offsets, sorted(offsets))
        self.assertTrue(all(o % TENSOR_ALIGN == 0 for o in offsets))
        for n, i in DENSE.items():   # the dense tensors in front are untouched, and each part ends before the next starts
            self.assertEqual(tensor(n), bytes([i.fill]) * i.nbytes)
        self.assertEqual(tensor(E.NGRAM_BIAS_NAME), bias.tobytes())
        self.assertEqual(tensor(E.NGRAM_NAME), rows.tobytes())
        self.assertLessEqual(t[E.NGRAM_BIAS_NAME]["offset"] + 5120, t[E.NGRAM_NAME]["offset"])
        self.assertEqual(meta["exl3"]["n_gram_table"], f"{E.NGRAM_FILE}'s rows byte for byte (3 bits per value) and head_bias")
        self.assertEqual([s["path"] for s in meta["sources"]], ["model-00001-of-00001.safetensors", E.NGRAM_FILE])
        self.assertEqual(ModelFile(str(out)).names(), ModelFile(str(base)).names())
        self.assertEqual(ModelFile(str(out)).read("tokenizer"), b"tokens")

    def test_a_table_of_128_value_rows_is_taken_when_the_bases_is(self):
        rows, bias = make_ngram(self.ck / E.NGRAM_FILE, k=8, width=128)
        entry = {"type": "Q8_0", "type_id": 8, "shape": [128, NG_ROWS], "bytes": NG_ROWS * 136}
        out, log = self.convert(self.base(table=(self.rng.integers(0, 256, NG_ROWS * 136, dtype=np.uint8).tobytes(), entry)))
        self.assertIn("EXL3 rows of 8 bits per value", log)
        meta, tensor = self.read(out)
        t = meta["tensors"]
        self.assertEqual({k: t[E.NGRAM_BIAS_NAME][k] for k in ("type", "shape", "bytes")}, {"type": "F16", "shape": [128, 16], "bytes": 4096})
        self.assertEqual({k: t[E.NGRAM_NAME][k] for k in ("type", "type_id", "shape", "bytes")},
                         {"type": "EXL3R_8", "type_id": 188, "shape": [128, NG_ROWS], "bytes": NG_ROWS * 130})
        self.assertEqual(tensor(E.NGRAM_BIAS_NAME), bias.tobytes())
        self.assertEqual(tensor(E.NGRAM_NAME), rows.tobytes())

    def test_the_pack_is_named_after_the_bases_model(self):
        make_ngram(self.ck / E.NGRAM_FILE, k=3)
        out, _ = self.convert(self.base(gguf_kv={"general.name": "Model"}))
        self.assertEqual(self.read(out)[0]["name"], "Model EXL3-3.68bpw")
        out, _ = self.convert(self.base(name="unnamed.basalt"), out="unnamed-out.basalt")   # no general.name: BASE's own name
        self.assertEqual(self.read(out)[0]["name"], "base EXL3-3.68bpw")

    def test_ngram_from_base_keeps_the_base_table_and_ignores_the_file(self):
        make_ngram(self.ck / E.NGRAM_FILE, k=3)
        table = self.rng.integers(0, 256, NG_ROWS * BASE_ROW_BYTES, dtype=np.uint8).tobytes()
        base = self.base(table=(table, NG_ENTRY))
        out, log = self.convert(base, ngram_from_base=True)
        self.assertIn(f"base.basalt's Q8_0 table; {E.NGRAM_FILE} is not used (--ngram-from-base)", log)
        meta, tensor = self.read(out)
        self.assertEqual(list(meta["tensors"]), list(DENSE) + [E.NGRAM_NAME])
        self.assertEqual({k: meta["tensors"][E.NGRAM_NAME][k] for k in ("type", "type_id", "shape", "bytes")}, {k: NG_ENTRY[k] for k in ("type", "type_id", "shape", "bytes")})
        self.assertEqual(tensor(E.NGRAM_NAME), table)
        self.assertEqual(meta["exl3"]["n_gram_table"], "base.basalt's Q8_0 table")
        self.assertEqual([s["path"] for s in meta["sources"]], ["model-00001-of-00001.safetensors"])

    def test_a_pack_with_the_checkpoints_table_is_a_base_and_keeps_its_bias(self):
        rows, bias = make_ngram(self.ck / E.NGRAM_FILE, k=3)
        first, _ = self.convert(self.base(), "first.basalt")
        for flags in ({"ngram_from_base": True}, {"ngram": False}):   # asked for, or no file in the checkpoint
            second, log = self.convert(first, "second.basalt", **flags)
            self.assertIn("first.basalt's EXL3R_3 table", log)
            meta, tensor = self.read(second)
            self.assertEqual(list(meta["tensors"]), list(DENSE) + [E.NGRAM_BIAS_NAME, E.NGRAM_NAME])
            self.assertEqual(tensor(E.NGRAM_BIAS_NAME), bias.tobytes())
            self.assertEqual(tensor(E.NGRAM_NAME), rows.tobytes())
            self.assertEqual((meta["tensors"][E.NGRAM_NAME]["type_id"], meta["tensors"][E.NGRAM_NAME]["shape"]), (183, [160, NG_ROWS]))
            self.assertEqual(meta["tensors"][E.NGRAM_BIAS_NAME]["shape"], [160, 16])
            make_ngram(self.ck / E.NGRAM_FILE, k=3)   # convert() removed the file for the second flag set
        # the checkpoint's file replaces the pack's table, with the bias of the file
        make_ngram(self.ck / E.NGRAM_FILE, k=5)
        third, _ = self.convert(first, "third.basalt")
        meta, _ = self.read(third)
        self.assertEqual(meta["tensors"][E.NGRAM_NAME]["type_id"], 185)

    def test_a_non_finite_scale_stops_the_conversion_and_leaves_no_file(self):
        make_ngram(self.ck / E.NGRAM_FILE, k=3, scale_bits=0x7C00)
        base = self.base()
        with self.assertRaises(SystemExit) as cm:
            self.convert(base)
        self.assertIn("row 5 has a non-finite scale", str(cm.exception))
        self.assertEqual(sorted(p.name for p in self.t.iterdir() if p.name.startswith("out")), [])

    def test_a_one_copy_base_gives_shapes_from_its_index_and_hc_fp8_and_none_of_its_other_forms(self):
        make_ngram(self.ck / E.NGRAM_FILE, k=3)
        base = self.base(one_copy=True, mtp_index=[MTP_NORM])   # the MTP layer's matrix only in hc_fp8
        out, log = self.convert(base)
        self.assertIn(convert.mtp_lost_note("base.basalt"), log)
        meta, tensor = self.read(out)
        self.assertEqual(list(meta["tensors"]), list(DENSE) + [E.NGRAM_BIAS_NAME, E.NGRAM_NAME])
        for n, i in DENSE.items():
            self.assertEqual(tensor(n), bytes([i.fill]) * i.nbytes)
        gone = {"dense_i8", "head_i8", "hc_fp8", "mtp/dense", "mtp/dense.index", "mtp/experts"}
        self.assertEqual(sorted(ModelFile(str(out)).names()), sorted(n for n in ModelFile(str(base)).names() if n not in gone))
        self.assertEqual(ModelFile(str(out)).read("mtp/draft_vocab"), b"V")
        self.assertIsNone(meta["mtp"])
        self.assertFalse({"dense_i8", "head_i8", "hc_fp8"} & set(meta))
        self.assertNotIn("dense_i8", meta["exl3"]["sections_from"]["copied"])

    def test_an_hc_fp8_base_keeps_its_mtp_layer_and_not_its_other_forms(self):
        make_ngram(self.ck / E.NGRAM_FILE, k=3)
        base = self.base(hc_fp8=True, mtp_index=[MTP_NORM, MTP_MIX])   # --hc-fp8 without --one-copy: the layer's own copies
        out, log = self.convert(base)
        self.assertNotIn(convert.mtp_lost_note("base.basalt"), log)
        self.assertEqual(sorted(ModelFile(str(out)).names()),
                         sorted(n for n in ModelFile(str(base)).names() if n not in ("dense_i8", "head_i8", "hc_fp8")))
        meta = self.read(out)[0]
        self.assertEqual(meta["mtp"], {"from": "checkpoint mtp.*"})
        self.assertFalse({"dense_i8", "head_i8", "hc_fp8"} & set(meta))

    def test_a_one_copy_base_whose_index_gives_another_shape_or_tensor_is_refused(self):
        make_ngram(self.ck / E.NGRAM_FILE, k=3)
        with self.assertRaises(SystemExit) as cm:
            self.convert(self.base(one_copy=True, index={"token_embd.weight": [32, 5]}))
        self.assertIn("token_embd.weight: the checkpoint's is [32, 4], ", str(cm.exception))
        self.assertIn("'s [32, 5]", str(cm.exception))
        with self.assertRaises(SystemExit) as cm:
            self.convert(self.base(one_copy=True, index={"blk.9.extra.weight": [4, 2]}))
        self.assertIn("has tensors the checkpoint does not: blk.9.extra.weight", str(cm.exception))

    def test_a_tensor_in_meta_keeps_its_shape_over_its_index_row(self):
        make_ngram(self.ck / E.NGRAM_FILE, k=3)
        self.convert(self.base(index={"token_embd.weight": [128, 0]}))   # a row flattens the shape: meta.tensors' is [32, 4]

    def test_a_base_with_other_tensors_is_still_refused(self):
        make_ngram(self.ck / E.NGRAM_FILE, k=3)
        with self.assertRaises(SystemExit) as cm:
            self.convert(self.base(extra="blk.9.extra.weight"))
        self.assertIn("has tensors the checkpoint does not: blk.9.extra.weight", str(cm.exception))
