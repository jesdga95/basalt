"""Tests for exl3_checkpoint.py on a small synthetic EXL3 checkpoint.

    python3 -m unittest discover -s tools/convert -p 'test_exl3_checkpoint.py'"""
import base64
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import exl3 as X  # noqa: E402
import exl3_checkpoint as E  # noqa: E402
import checkpoint as C  # noqa: E402
import convert  # noqa: E402
import model_sections as S  # noqa: E402
from test_checkpoint import write_safetensors  # noqa: E402
from exl3_ngram_fixture import NG_KV, NG_OFFSETS, NG_ROWS, NG_VOCAB, NG_WIDTH, make_ngram  # noqa: E402

H, FF, NL, NE = 256, 128, 2, 3


def make(d: Path, k2=(4, 3), drop=None, extra=None, mismatch=None, shards=2):
    """A checkpoint of NL layers of NE experts, layer l at k2[l] half-bits; returns name -> array."""
    rng = np.random.default_rng(7)
    cfg = {"text_config": {"num_hidden_layers": NL, "num_experts": NE, "hidden_size": H, "moe_intermediate_size": FF},
           "quantization_config": {"quant_method": "exl3", "bits": 2.0, "codebook": "mul1"}}
    (d / "config.json").write_text(json.dumps(cfg))
    t, arrays = {}, {}
    for l in range(NL):
        for e in range(NE):
            for r, (k, n) in (("gate_proj", (H, FF)), ("up_proj", (H, FF)), ("down_proj", (FF, H))):
                p = f"model.language_model.layers.{l}.mlp.experts.{e}.{r}."
                words = 8 * (mismatch[1] if mismatch and mismatch[0] == (l, e, r) else k2[l])
                tr = rng.integers(0, 65536, size=(k // 16, n // 16, words), dtype=np.uint16)
                suh = (rng.standard_normal(k) * 0.02).astype("<f2")
                svh = rng.standard_normal(n).astype("<f2")
                arrays[p + "trellis"], arrays[p + "suh"], arrays[p + "svh"] = tr, suh, svh
                t[p + "trellis"] = ("I16", tr.shape, tr.tobytes())
                t[p + "suh"] = ("F16", suh.shape, suh.tobytes())
                t[p + "svh"] = ("F16", svh.shape, svh.tobytes())
                t[p + "mul1"] = ("I32", (), np.array(X.MUL1_MULT, dtype="<u4").tobytes())
    t["lm_head.suh"] = ("F16", (4,), np.zeros(4, "<f2").tobytes())   # non-expert tensors are ignored here
    for k in drop or ():
        del t[k]
    t.update(extra or {})
    names = list(t)
    for i in range(shards):
        part = names[i * len(names) // shards:(i + 1) * len(names) // shards]
        write_safetensors(d / f"model-{i + 1:05}-of-{shards:05}.safetensors", {k: t[k] for k in part})
    return arrays


class NgramTableTest(unittest.TestCase):
    def test_the_table_is_the_files_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / E.NGRAM_FILE
            rows, bias = make_ngram(p, k=3)
            ng = E.NgramTable(p, NG_KV, NG_ROWS, NG_WIDTH)
            self.assertEqual((ng.k, ng.rows, ng.row_bytes, ng.type_id, ng.type_name), (3, NG_ROWS, 62, 183, "EXL3R_3"))
            part = ng.part()
            self.assertEqual((part.size, b"".join(part.chunks)), (rows.nbytes, rows.tobytes()))
            self.assertEqual(ng.bias, bias.tobytes())
            self.assertEqual(ng.bias_shape, [160, 16])

    def test_every_bitrate_is_a_row_type(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / E.NGRAM_FILE
            for k in range(1, 9):
                make_ngram(p, k=k)
                ng = E.NgramTable(p, NG_KV, NG_ROWS, NG_WIDTH)
                self.assertEqual((ng.type_id, ng.row_bytes), (180 + k, 2 + 20 * k))

    def test_rows_are_the_base_tables_width(self):
        # Qwen4-35B-A3B's table is 128 values a row (n_embd 2048 / 16), Flash-Next's 160
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / E.NGRAM_FILE
            rows, bias = make_ngram(p, k=8, width=128)
            ng = E.NgramTable(p, NG_KV, NG_ROWS, 128)
            self.assertEqual((ng.k, ng.row_bytes, ng.type_id, ng.bias_shape), (8, 2 + 16 * 8, 188, [128, 16]))
            self.assertEqual(ng.bias, bias.tobytes())
            self.assertEqual(b"".join(ng.part().chunks), rows.tobytes())
            with self.assertRaisesRegex(S.ConvertError, "rows of 128 values, the base pack's table 160.*--ngram-from-base"):
                E.NgramTable(p, NG_KV, NG_ROWS, 160)
            make_ngram(p, k=3, width=128, row_words=1 + 160 * 3 // 16)   # rows of 160 in a table of 128
            with self.assertRaisesRegex(S.ConvertError, "not a scale and a ring of 128 values"):
                E.NgramTable(p, NG_KV, NG_ROWS, 128)

    def test_other_tables_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / E.NGRAM_FILE
            bad = [({"gap": True}, NG_ROWS), ({"offsets": [0] + NG_OFFSETS[1:-1] + [NG_OFFSETS[-1] + 1]}, NG_ROWS),
                   ({"fmt": "other"}, NG_ROWS), ({}, NG_ROWS + 1), ({"bias_value": np.inf}, NG_ROWS),
                   ({"bias_value": np.nan}, NG_ROWS), ({"cut": 8}, NG_ROWS), ({"k": 9}, NG_ROWS),
                   ({"md": {"K": "4"}}, NG_ROWS), ({"md": {"rows": str(NG_ROWS + 1)}}, NG_ROWS)]
            for kw, rows in bad:
                make_ngram(p, **kw)
                with self.assertRaises(S.ConvertError, msg=str(kw)):
                    E.NgramTable(p, NG_KV, rows, NG_WIDTH)
            make_ngram(p)
            for key in ("head_offsets", "head_vocab_sizes", "layer_multipliers"):
                with self.assertRaises(S.ConvertError, msg=key):
                    E.NgramTable(p, {k: v for k, v in NG_KV.items() if not k.endswith(key)}, NG_ROWS, NG_WIDTH)
            with self.assertRaises(S.ConvertError):
                E.NgramTable(p, {**NG_KV, "m.ple.head_vocab_sizes": NG_VOCAB[::-1]}, NG_ROWS, NG_WIDTH)

    def test_a_non_finite_row_scale_is_refused_while_the_rows_are_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / E.NGRAM_FILE
            for bits in (0x7C00, 0xFC00, 0x7E00, 0xFFFF):
                make_ngram(p, scale_bits=bits)
                ng = E.NgramTable(p, NG_KV, NG_ROWS, NG_WIDTH)
                with self.assertRaisesRegex(S.ConvertError, "row 5 has a non-finite scale"):
                    b"".join(ng.part().chunks)
                with self.assertRaisesRegex(S.ConvertError, "row 5 has a non-finite scale"):
                    b"".join(ng._chunks(chunk=3 * ng.row_bytes + 1))   # across chunk boundaries
            make_ngram(p, scale_bits=0x7BFF)   # the largest finite fp16
            ng = E.NgramTable(p, NG_KV, NG_ROWS, NG_WIDTH)
            self.assertEqual(b"".join(ng._chunks(chunk=1)), b"".join(ng.part().chunks))

    def test_a_table_cut_short_after_its_header_check_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / E.NGRAM_FILE
            make_ngram(p)
            ng = E.NgramTable(p, NG_KV, NG_ROWS, NG_WIDTH)
            os.truncate(p, ng.offset + ng.row_bytes)   # one row left of the table
            with self.assertRaises(S.ConvertError):
                for _ in ng._chunks(chunk=ng.row_bytes):
                    pass

    def test_padding_rows_past_the_heads_are_kept_and_too_few_rows_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / E.NGRAM_FILE
            make_ngram(p, shard_rows=(12, 12, 10))   # 3 rows past the heads' 31, as a real table pads its end
            self.assertEqual(E.NgramTable(p, NG_KV, NG_ROWS + 3, NG_WIDTH).rows, NG_ROWS + 3)
            make_ngram(p, shard_rows=(12, 12, 5))
            with self.assertRaises(S.ConvertError):
                E.NgramTable(p, NG_KV, NG_ROWS - 2, NG_WIDTH)


class DenseJobTest(unittest.TestCase):
    def test_rows_are_the_weight_as_q8_0_or_q6_k(self):
        with tempfile.TemporaryDirectory() as tmp:
            rng = np.random.default_rng(5)
            k_in, n_out = 256, 256
            tr = rng.integers(0, 65536, size=(k_in // 16, n_out // 16, 32), dtype=np.uint16)
            suh = (rng.standard_normal(k_in) * 0.02).astype("<f2")
            svh = rng.standard_normal(n_out).astype("<f2")
            p = Path(tmp) / "m.safetensors"
            write_safetensors(p, {"trellis": ("I16", tr.shape, tr.tobytes()), "suh": ("F16", suh.shape, suh.tobytes()),
                                  "svh": ("F16", svh.shape, svh.tobytes())})
            head, base = S.read_safetensors_header(p)
            part = lambda k: (p, base + head[k]["data_offsets"][0], head[k]["dtype"], head[k]["shape"], 0)
            parts = (part("trellis"), part("suh"), part("svh"))
            want = X.weight(tr, suh, svh).T[128:256].astype(np.float32)
            for ty, tol in (("Q8_0", 1 / 127), ("Q6_K", 1 / 31)):
                raw = np.frombuffer(E._dense_job(("rows", parts, 128, 128, None, ty)), dtype=np.uint8)
                got = S._dequantize(raw, ty).reshape(128, k_in)
                self.assertLess(np.abs(got - want).max(), tol * np.abs(want).max(), ty)
            self.assertEqual(len(E._dense_job(("rows", parts, 128, 128, None, "Q6_K"))), 128 * k_in // 256 * 210)


class GdnGeometryTest(unittest.TestCase):
    """Exl3Dense reorders the GDN rows and columns with the checkpoint's own head counts, as the BF16 path does."""

    def test_the_index_follows_the_checkpoints_heads(self):
        for k_heads, v_heads in ((16, 48), (16, 32)):    # Flash-Next, Qwen4-35B-A3B
            d = E.Exl3Dense.__new__(E.Exl3Dense)
            d.gdn, d.gdn_first = (k_heads, v_heads, 128), 2 * k_heads * 128
            qkv, z = 2 * k_heads * 128 + v_heads * 128, v_heads * 128
            t = lambda how, ne: types.SimpleNamespace(src=how, how=how, ne=ne, type_name="Q8_0")
            d.tensors = {"qkv": t("vrows", (256, qkv)), "z": t("zrows", (256, z)), "out": t("vcols", (z, 256))}
            d.ck = types.SimpleNamespace(t={h: (None, 0, "EXL3") for h in ("vrows", "zrows", "vcols")},
                                         parts={h: () for h in ("vrows", "zrows", "vcols")})
            idx = {n: next(d.jobs(n))[4] for n in d.tensors}
            np.testing.assert_array_equal(idx["qkv"], S.gdn_index(qkv, d.gdn_first, v_heads, k_heads, 128))
            np.testing.assert_array_equal(idx["z"], S.gdn_index(z, 0, v_heads, k_heads, 128))
            np.testing.assert_array_equal(idx["out"], idx["z"])


class MatTypeTest(unittest.TestCase):
    """The stored type of a projection: Q6_K up to 6 bits per weight where rows are whole 256-value blocks."""

    @staticmethod
    def dense(q6k=True):
        d = E.Exl3Dense.__new__(E.Exl3Dense)
        d.q6k = q6k
        # a matrix of k2 half-bits: parts = (trellis, suh, svh), the trellis's shape [k / 16, n / 16, 8 k2]
        d.ck = types.SimpleNamespace(parts={f"m{k2}": (("p", 0, "I16", [16, 8, 8 * k2], 0), None, None) for k2 in (6, 7, 8, 12, 14, 16)})
        return d

    def test_rule(self):
        d = self.dense()
        for k2, ne0, want in ((6, 2560, "Q6_K"), (7, 2560, "Q6_K"), (8, 2560, "Q6_K"), (12, 2560, "Q6_K"),
                              (14, 2560, "Q8_0"), (16, 2560, "Q8_0"), (8, 2688, "Q8_0"), (14, 2688, "Q8_0")):
            self.assertEqual(d._mat_type(f"m{k2}", [ne0, 64]), want, (k2, ne0))
        self.assertEqual(d._mat_type("not an exl3 matrix", [2560, 64]), "Q6_K")

    def test_dense_q8_0_forces_q8_0(self):
        d = self.dense(q6k=False)
        for k2 in (6, 8, 12, 14):
            self.assertEqual(d._mat_type(f"m{k2}", [2560, 64]), "Q8_0")


class VocabularyTest(unittest.TestCase):
    def tokenizer(self, d: Path, **over):
        files = {"vocab.json": json.dumps({"a": 0, "b": 1, "ab": 2}), "merges.txt": "a b\n",
                 "tokenizer_config.json": json.dumps({"added_tokens_decoder": {"3": {"content": "<|x|>"}},
                                                      "eos_token": "<|x|>", "pad_token": "b"}),
                 "config.json": json.dumps({"text_config": {"bos_token_id": 1}})}
        files.update(over)
        for n, text in files.items():
            (d / n).write_text(text)

    KV = {"tokenizer.ggml.tokens": ["a", "b", "ab", "<|x|>", "[PAD4]"], "tokenizer.ggml.merges": ["a b"],
          "tokenizer.ggml.eos_token_id": 3, "tokenizer.ggml.padding_token_id": 1, "tokenizer.ggml.bos_token_id": 1,
          "tokenizer.ggml.add_bos_token": False}

    def test_the_base_pack_must_have_the_checkpoints_tokenizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self.tokenizer(d)
            kv = self.KV
            E.check_vocabulary(d, kv)
            for bad in ({**kv, "tokenizer.ggml.tokens": ["a", "b", "ba", "<|x|>"]},
                        {**kv, "tokenizer.ggml.tokens": ["a", "b", "ab"]},
                        {**kv, "tokenizer.ggml.merges": ["b a"]}, {}):
                with self.assertRaises(S.ConvertError):
                    E.check_vocabulary(d, bad)
            (d / "vocab.json").unlink()
            with self.assertRaises(S.ConvertError):
                E.check_vocabulary(d, kv)

    def refused(self, why, kv, **over):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self.tokenizer(d, **over)
            with self.assertRaises(S.ConvertError) as cm:
                E.check_vocabulary(d, kv)
            self.assertIn(why, str(cm.exception))

    def test_an_id_only_the_base_assigns_is_refused_unless_it_is_padding(self):
        kv = self.KV
        # the base assigns id 4 a real token the checkpoint lacks
        self.refused("assigns token 'extra' to id 4", {**kv, "tokenizer.ggml.tokens": kv["tokenizer.ggml.tokens"][:4] + ["extra"]})
        # ids past the checkpoint's last one that are `[PADn]` in the base are padding
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self.tokenizer(d)
            E.check_vocabulary(d, {**kv, "tokenizer.ggml.tokens": kv["tokenizer.ggml.tokens"] + ["[PAD5]"]})
            self.refused("assigns token", {**kv, "tokenizer.ggml.tokens": kv["tokenizer.ggml.tokens"] + ["[PAD9]"]})
        # or `<|reserved_token_n|>`, as a pack built from tiktoken.model names them
        tokens = kv["tokenizer.ggml.tokens"][:4]
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self.tokenizer(d)
            E.check_vocabulary(d, {**kv, "tokenizer.ggml.tokens": tokens + ["<|reserved_token_4|>"]})
        self.refused("assigns token '<|reserved_token_5|>' to id 4", {**kv, "tokenizer.ggml.tokens": tokens + ["<|reserved_token_5|>"]})

    def test_a_base_may_have_the_merges_of_the_checkpoints_tiktoken_model(self):
        # tiktoken_tokenizer.merges lists every split of an entry, merges.txt one: abc is a + bc and ab + c
        ranks = [bytes([b]) for b in range(256)] + [b"ab", b"bc", b"abc"]
        model = "".join(f"{base64.b64encode(t).decode()} {r}\n" for r, t in enumerate(ranks))
        every = {**self.KV, "tokenizer.ggml.merges": ["a b", "b c", "a bc", "ab c"]}
        files = {"merges.txt": "a b\nb c\nab c\n", "tiktoken.model": model}
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self.tokenizer(d, **files)
            E.check_vocabulary(d, every)
            E.check_vocabulary(d, {**self.KV, "tokenizer.ggml.merges": ["a b", "b c", "ab c"]})   # merges.txt's own
        self.refused("merges", {**self.KV, "tokenizer.ggml.merges": ["a b", "b c", "ab c", "a bc"]}, **files)   # neither
        self.refused("merges", every, **{"merges.txt": files["merges.txt"]})   # no tiktoken.model

    def test_merges_must_match_when_either_side_has_them(self):
        kv = self.KV
        self.refused("merges", {k: v for k, v in kv.items() if k != "tokenizer.ggml.merges"})   # the base has none
        self.refused("merges", {**kv, "tokenizer.ggml.merges": []})
        no = {k: v for k, v in kv.items() if k != "tokenizer.ggml.merges"}
        with tempfile.TemporaryDirectory() as tmp:   # neither has any
            d = Path(tmp)
            self.tokenizer(d, **{"merges.txt": "#version: 0.2\n"})
            E.check_vocabulary(d, no)
        self.refused("merges", kv, **{"merges.txt": "#version: 0.2\n"})   # only the base has them

    def test_the_special_token_ids_must_match(self):
        kv = self.KV
        for key, v in (("eos_token_id", 2), ("padding_token_id", 0), ("bos_token_id", 3)):
            self.refused("tokenizer.ggml." + key, {**kv, "tokenizer.ggml." + key: v})
        no_bos = {k: v for k, v in kv.items() if k != "tokenizer.ggml.bos_token_id"}
        with tempfile.TemporaryDirectory() as tmp:   # no BOS is added on either side: a base without the id passes
            self.tokenizer(Path(tmp))
            E.check_vocabulary(Path(tmp), no_bos)
        self.refused("tokenizer.ggml.bos_token_id", no_bos, **{"tokenizer_config.json": json.dumps(
            {"added_tokens_decoder": {"3": {"content": "<|x|>"}}, "eos_token": "<|x|>", "pad_token": "b",
             "add_bos_token": True})})
        self.refused("add_bos_token", {**no_bos, "tokenizer.ggml.add_bos_token": True})
        self.refused("add_bos_token", {**kv, "tokenizer.ggml.add_bos_token": True})
        self.refused("tokenizer.ggml.eos_token_id is 2", kv, **{"tokenizer_config.json": json.dumps(
            {"added_tokens_decoder": {"3": {"content": "<|x|>"}}, "eos_token": "ab", "pad_token": "b"})})


class NgramSourceTest(unittest.TestCase):
    def test_the_line_names_the_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / E.NGRAM_FILE
            make_ngram(p, k=3)
            ng = E.NgramTable(p, NG_KV, NG_ROWS, NG_WIDTH)
            line = E.ngram_source(ng, tmp, "base.basalt", "Q8_0")
            self.assertIn("3 bits per value", line)
            self.assertIn(f"{NG_ROWS} rows", line)
            self.assertNotIn("base.basalt", line)
            line = E.ngram_source(None, tmp, "base.basalt", "Q8_0")
            self.assertIn("base.basalt's Q8_0 table", line)
            self.assertIn(f"has no {E.NGRAM_FILE}", line)
            line = E.ngram_source(None, tmp, "base.basalt", "Q8_0", True)
            self.assertIn("--ngram-from-base", line)


class Exl3CheckpointTest(unittest.TestCase):
    def test_model_q_model_shards_are_refused(self):
        for renamed in ((1, 2), (2,)):
            with self.subTest(renamed=renamed), tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp)
                make(d)
                for i in renamed:
                    shard = d / f"model-{i:05d}-of-00002.safetensors"
                    shard.rename(d / shard.name.replace("model-", "model-q-model-"))
                with self.assertRaises(S.ConvertError):
                    E.Exl3Checkpoint(d)

    def test_blobs_hold_the_checkpoint_weights(self):
        with tempfile.TemporaryDirectory() as tmp, S.worker_pool(2) as pool:
            d = Path(tmp)
            arrays = make(d)
            ex = E.Exl3Experts(E.Exl3Checkpoint(d))
            data = b"".join(ex.chunks(pool, group=2))
            self.assertEqual(len(data), ex.total)
            text = ex.layout_text().decode()
            self.assertTrue(text.startswith("# experts v5: "))
            self.assertIn("(n_expert 3, total %d)" % ex.total, text)
            rows = [[int(v) for v in ln.split()] for ln in text.splitlines()[1:]]
            self.assertEqual([r[1:3] for r in rows], [[164, 164], [163, 163]])
            for l, gt, dt, off, blob in rows:
                self.assertEqual(blob, 3 * H * FF * (gt - 160) // 16 + 6 * (H + FF))
                for e in range(NE):
                    b = np.frombuffer(data, np.uint8, blob, off + e * blob)
                    at = 0
                    vec = b[blob - 6 * (H + FF):].view("<f2")
                    vat = 0
                    for r, (k, n) in (("gate_proj", (H, FF)), ("up_proj", (H, FF)), ("down_proj", (FF, H))):
                        p = f"model.language_model.layers.{l}.mlp.experts.{e}.{r}."
                        nb = k * n * (gt - 160) // 16
                        tr = b[at:at + nb].view("<u2").reshape(n // 16, k // 16, -1).transpose(1, 0, 2)
                        at += nb
                        self.assertTrue(np.array_equal(tr, arrays[p + "trellis"]), p)
                        suh, svh = vec[vat:vat + k], vec[vat + k:vat + k + n]
                        vat += k + n
                        self.assertTrue(np.array_equal(suh, arrays[p + "suh"]) and np.array_equal(svh, arrays[p + "svh"]), p)
            self.assertEqual(ex.bitrates(), {"2/2": [0], "1.5/1.5": [1]})

    def refused(self, why, **kw):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            make(d, **kw)
            with self.assertRaises(S.ConvertError) as cm:
                E.Exl3Experts(E.Exl3Checkpoint(d))
            self.assertIn(why, str(cm.exception))

    def test_refusals(self):
        p = "model.language_model.layers.1.mlp.experts.2."
        self.refused("only the mul1 codebook", drop=[p + "up_proj.mul1"])
        self.refused("has no", drop=[p + "down_proj.svh"])
        self.refused("unexpected expert tensor", extra={p + "gate_proj.mcg": ("I32", (), b"\0" * 4)})
        self.refused("unexpected expert tensor", extra={p + "gate_proj.su": ("I16", (16,), b"\0" * 32)})
        self.refused("unexpected expert tensor",
                     extra={"model.language_model.layers.2.mlp.experts.0.gate_proj.suh": ("F16", (H,), b"\0" * 2 * H)})
        self.refused("holds 0xcbac1fed, expected 0x83dcd12d", extra={p + "gate_proj.mul1": ("I32", (), np.array(0xCBAC1FED, "<u4").tobytes())})
        self.refused("expected an I32 scalar", extra={p + "gate_proj.mul1": ("I32", (1,), np.array([X.MUL1_MULT], "<u4").tobytes())})
        self.refused("gate is 2.0 bpw and up 1.5", mismatch=((0, 1, "up_proj"), 3))
        self.refused("one bitrate per layer", mismatch=((0, 1, "down_proj"), 6))
        self.refused("not a known EXL3 bitrate", mismatch=((0, 0, "gate_proj"), 9))

    def test_an_ngram_file_beside_the_shards_is_not_a_shard(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            make(d)
            write_safetensors(d / E.NGRAM_FILE, {"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.head_bias":
                                                 ("F16", (2, 160), np.zeros((2, 160), "<f2").tobytes())})
            ck = E.Exl3Checkpoint(d)
            self.assertFalse(any("ngram" in k for k in ck.order))
            E.Exl3Experts(ck)
            self.assertNotIn("per_layer_token_embd.weight", E.DenseView(ck).t)

    def test_a_missing_shard_or_other_format_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            make(d)
            (d / "model-00002-of-00002.safetensors").unlink()
            with self.assertRaises(S.ConvertError):
                E.Exl3Checkpoint(d)
            make(d)
            cfg = json.loads((d / "config.json").read_text())
            cfg["quantization_config"]["quant_method"] = "awq"
            (d / "config.json").write_text(json.dumps(cfg))
            with self.assertRaises(S.ConvertError):
                E.Exl3Checkpoint(d)

    def test_many_shards_bound_open_handles_and_preserve_expert_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            make(d, shards=E._MAX_OPEN_SHARDS + 4)
            ex = E.Exl3Experts(E.Exl3Checkpoint(d))
            entries = ex.entries[0] + ex.entries[1]
            expected = E._expert_job(entries)
            opened = []
            real_open = open

            def limited_open(*args, **kwargs):
                self.assertLess(sum(not fh.closed for fh in opened), E._MAX_OPEN_SHARDS)
                fh = real_open(*args, **kwargs)
                opened.append(fh)
                return fh

            with mock.patch("builtins.open", side_effect=limited_open):
                ex._check_range()
                self.assertTrue(all(fh.closed for fh in opened))
                # Revisit evicted shards at their original offsets.
                self.assertEqual(E._expert_job(entries * 2), expected * 2)
            self.assertTrue(all(fh.closed for fh in opened))

    def test_expert_job_opens_each_shard_once_and_closes_handles(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            make(d)
            ck = E.Exl3Checkpoint(d)
            ex = E.Exl3Experts(ck)
            shards = set(ck.shards)
            real_open = open
            counts, opened = {}, []

            def spy_open(file, *args, **kwargs):
                fh = real_open(file, *args, **kwargs)
                if isinstance(file, (str, os.PathLike)) and Path(file) in shards:
                    p = Path(file)
                    counts[p] = counts.get(p, 0) + 1
                    opened.append(fh)
                return fh

            with mock.patch("builtins.open", side_effect=spy_open):
                blob = E._expert_job(ex.entries[0] + ex.entries[1])
            self.assertEqual(len(blob), ex.total)
            self.assertEqual(counts, {s: 1 for s in shards})
            self.assertTrue(all(fh.closed for fh in opened))

            # Early error return on a non-finite scale vector still closes opened shard handles.
            p = "model.language_model.layers.0.mlp.experts.0.gate_proj.suh"
            bad_suh = np.zeros(H, "<f2")
            bad_suh[0] = np.nan
            make(d, extra={p: ("F16", (H,), bad_suh.tobytes())})
            ck2 = E.Exl3Checkpoint(d)
            # Build entries without failing in _check_range so _expert_job sees the NaN vector.
            with mock.patch.object(E.Exl3Experts, "_check_range", lambda self: None):
                ex2 = E.Exl3Experts(ck2)
            counts.clear()
            opened.clear()
            with mock.patch("builtins.open", side_effect=spy_open):
                err = E._expert_job(ex2.entries[0] + ex2.entries[1])
            self.assertIsInstance(err, str)
            self.assertIn("non-finite", err)
            self.assertTrue(opened)
            self.assertTrue(all(fh.closed for fh in opened))


class ExtentTest(unittest.TestCase):
    """A tensor's bytes are its shape's worth, wherever it lies in a shard."""

    def refused(self, name, **kw):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            make(d, **kw)
            with self.assertRaises(S.ConvertError) as cm:
                E.Exl3Checkpoint(d)
            self.assertIn(name, str(cm.exception))
            self.assertIn("bytes", str(cm.exception))

    def test_a_short_tensor_followed_by_valid_data_is_refused(self):
        p = "model.language_model.layers.0.mlp.experts.1."
        # replaced in place, so more tensors follow it in its shard
        self.refused(p + "up_proj.svh", extra={p + "up_proj.svh": ("F16", (FF,), b"\0\0")})
        self.refused(p + "gate_proj.suh", extra={p + "gate_proj.suh": ("F16", (H,), b"\0" * 2 * H + b"\0\0")})
        self.refused(p + "down_proj.trellis", extra={p + "down_proj.trellis": (
            "I16", (FF // 16, H // 16, 32), np.zeros((FF // 16, H // 16, 16), "<u2").tobytes())})
        self.refused("lm_head.weight", extra={"lm_head.weight": ("BF16", (4, 4), b"\0" * 8), "z.weight": ("F32", (2,), b"\0" * 8)})
        self.refused("model.signs", extra={"model.signs": ("F16", (2, 256), b"\0" * 512)})
        with tempfile.TemporaryDirectory() as tmp:   # the unmodified one is read
            make(Path(tmp))
            E.Exl3Checkpoint(Path(tmp))


class ConfigTest(unittest.TestCase):
    TEXT = {"num_hidden_layers": 4, "hidden_size": 64, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 16, "rms_norm_eps": 1e-6, "num_experts": 8, "num_experts_per_tok": 3, "eos_token_id": 9,
            "partial_rotary_factor": 0.25,
            "rope_parameters": {"rope_theta": 1e7, "rope_type": "default", "mrope_section": [2, 1, 1]}}

    @staticmethod
    def kv(text, image=7):
        ck = types.SimpleNamespace(config={"text_config": text, "image_token_id": image}, text=text)
        return C.inference_kv(ck)

    def check(self, base, mine, image=7):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            make(d)
            cfg = json.loads((d / "config.json").read_text())
            cfg["text_config"].update(mine)
            cfg["image_token_id"] = image
            (d / "config.json").write_text(json.dumps(cfg))
            E.check_config(E.Exl3Checkpoint(d), self.kv({**self.TEXT, **base}))

    def mine(self, **over):
        return {**self.TEXT, **over}

    def test_a_matching_config_passes(self):
        self.check({}, self.mine())

    def test_a_mismatch_names_both_values(self):
        rope = lambda **kw: {**self.TEXT["rope_parameters"], **kw}
        for over, key, mine, base in (({"num_experts_per_tok": 8}, "expert_used_count", "8", "3"),
                                      ({"num_experts": 16}, "expert_count", "16", "8"),
                                      ({"rope_parameters": rope(rope_theta=5e5)}, "rope.freq_base", "500000.0", "10000000.0"),
                                      ({"rope_parameters": rope(mrope_section=[1, 1, 2])}, "rope.dimension_sections", "[1, 1, 2, 0]", "[2, 1, 1, 0]")):
            with self.assertRaises(S.ConvertError) as cm:
                self.check({}, self.mine(**over))
            msg = str(cm.exception)
            self.assertIn(key, msg)
            self.assertIn(f"{mine} in the checkpoint", msg)
            self.assertIn(f"{base} in the base", msg)

    def test_rope_scaling_is_refused(self):
        scaled = {**self.TEXT["rope_parameters"], "rope_type": "yarn", "factor": 4.0}
        with self.assertRaises(S.ConvertError) as cm:
            self.check({}, self.mine(rope_parameters=scaled))
        self.assertIn("yarn", str(cm.exception))
        with self.assertRaises(S.ConvertError) as cm:
            self.check({}, self.mine(), image=8)   # the token ids too
        self.assertIn("ple.image_token_id", str(cm.exception))


class RangeTest(unittest.TestCase):
    def refused(self, why, **kw):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            make(d, **kw)
            with self.assertRaises(S.ConvertError) as cm:
                E.Exl3Experts(E.Exl3Checkpoint(d))
            self.assertIn(why, str(cm.exception))

    def test_scales_that_can_overflow_fp16_are_refused(self):
        p = "model.language_model.layers.1.mlp.experts.2.down_proj."
        big = lambda n: ("F16", (n,), np.full(n, 16, "<f2").tobytes())
        # 3.453125 x 16 x 16 x 128 = 113152
        self.refused("layer 1 expert 2 down_proj: its weights can reach 113152", extra={p + "suh": big(FF), p + "svh": big(H)})
        # either vector alone at 16 with the other at 1 is 7076 and passes
        with tempfile.TemporaryDirectory() as tmp:
            make(Path(tmp), extra={p + "suh": big(FF), p + "svh": ("F16", (H,), np.ones(H, "<f2").tobytes())})
            E.Exl3Experts(E.Exl3Checkpoint(Path(tmp)))

    def test_the_bound_covers_the_weights(self):
        # an all-zero trellis decodes to the codebook's value at state 0, which is its largest magnitude
        tr = np.zeros((8, 8, 16), "<u2")
        w = X.weight(tr, np.full(128, 16, "<f2"), np.full(128, 16, "<f2"))
        self.assertGreater(np.abs(w).max(), 65504)
        self.assertLessEqual(np.abs(w).max(), np.abs(X.mul1_table().astype(np.float32)).max() * 16 * 16 * 128 * (1 + 1e-9))

    def test_non_finite_scales_are_refused(self):
        p = "model.language_model.layers.1.mlp.experts.2.down_proj."
        for part, n, other, other_n in (("suh", FF, "svh", H), ("svh", H, "suh", FF)):
            for val in (np.nan, np.inf, -np.inf):
                with self.subTest(part=part, val=val):
                    vec = np.ones(n, "<f2")
                    vec[3] = val
                    zeros = np.zeros(other_n, "<f2")   # even with the partner vector at 0 (inf * 0 -> nan)
                    self.refused(f"layer 1 expert 2 down_proj: {part} has a non-finite value",
                                 extra={p + part: ("F16", (n,), vec.tobytes()),
                                        p + other: ("F16", (other_n,), zeros.tobytes())})
        with tempfile.TemporaryDirectory() as tmp:
            make(Path(tmp))
            with mock.patch.object(X, "mul1_table", return_value=np.array([np.nan], dtype=np.float32)):
                with self.assertRaisesRegex(S.ConvertError, "weight bound is non-finite"):
                    E.Exl3Experts(E.Exl3Checkpoint(Path(tmp)))

    def test_check_range_opens_each_shard_once_and_closes_handles(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            make(d)
            ck = E.Exl3Checkpoint(d)
            shards = set(ck.shards)
            real_open = open
            counts, opened = {}, []

            def spy_open(file, *args, **kwargs):
                fh = real_open(file, *args, **kwargs)
                if isinstance(file, (str, os.PathLike)) and Path(file) in shards:
                    p = Path(file)
                    counts[p] = counts.get(p, 0) + 1
                    opened.append(fh)
                return fh

            with mock.patch("builtins.open", side_effect=spy_open):
                E.Exl3Experts(ck)
            self.assertEqual(counts, {s: 1 for s in shards})
            self.assertTrue(all(fh.closed for fh in opened))

            # Closing also happens when _check_range raises on a NaN scale.
            p = "model.language_model.layers.1.mlp.experts.2.down_proj.svh"
            bad = np.ones(H, "<f2")
            bad[0] = np.nan
            make(d, extra={p: ("F16", (H,), bad.tobytes())})
            ck2 = E.Exl3Checkpoint(d)
            counts.clear()
            opened.clear()
            with mock.patch("builtins.open", side_effect=spy_open), self.assertRaises(S.ConvertError):
                E.Exl3Experts(ck2)
            self.assertTrue(opened)
            self.assertTrue(all(fh.closed for fh in opened))


class PlainTensorTest(unittest.TestCase):
    """A dense tensor stored as plain F16 or F32 (an output head) is quantized from its float rows."""

    @staticmethod
    def dense(tmp, dt, rows=70, cols=64, ty="Q8_0", how="id"):
        rng = np.random.default_rng(3)
        x = (rng.standard_normal((rows, cols)) * 2).astype("<f2" if dt == "F16" else "<f4")
        p = Path(tmp) / "m.safetensors"
        write_safetensors(p, {"pad": ("F32", (3,), b"\0" * 12), "lm_head.weight": (dt, x.shape, x.tobytes())})
        head, base = S.read_safetensors_header(p)
        d = E.Exl3Dense.__new__(E.Exl3Dense)
        d.q6k = True
        d.ck = types.SimpleNamespace(t={"lm_head.weight": (p, base + head["lm_head.weight"]["data_offsets"][0], dt, [rows, cols], x.nbytes)}, parts={})
        d.tensors = {"output.weight": C.Tensor("output.weight", ty, "lm_head.weight", how, [cols, rows])}
        return d, x.astype(np.float32)

    def test_rows_are_quantized_like_bf16_ones(self):
        with tempfile.TemporaryDirectory() as tmp, S.worker_pool(2) as pool:
            for dt in ("F16", "F32"):
                d, x = self.dense(tmp, dt)
                d._check_sources()
                C.VALUES_PER_JOB, saved = 64 * 16, C.VALUES_PER_JOB   # several jobs
                try:
                    jobs = list(d.jobs("output.weight"))
                    got = b"".join(d.chunks("output.weight", pool))
                finally:
                    C.VALUES_PER_JOB = saved
                self.assertGreater(len(jobs), 1)
                self.assertEqual(got, S.q8_0(x.reshape(-1)), dt)
                self.assertEqual(len(got), d.tensors["output.weight"].expected_bytes())

    def test_unreadable_sources_are_refused_before_anything_is_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            d, _ = self.dense(tmp, "F16")
            d.ck.t["lm_head.weight"] = d.ck.t["lm_head.weight"][:2] + ("F8_E4M3",) + d.ck.t["lm_head.weight"][3:]
            with self.assertRaises(S.ConvertError) as cm:
                d._check_sources()
            self.assertIn("lm_head.weight is F8_E4M3", str(cm.exception))
            d, _ = self.dense(tmp, "F32", how="vcols")
            with self.assertRaises(S.ConvertError) as cm:
                d._check_sources()
            self.assertIn("lm_head.weight is F32", str(cm.exception))


class EmbeddingGroupsTest(unittest.TestCase):
    def test_an_embedding_without_groups_names_its_tensor(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            stem = "model.language_model.embed_tokens"
            make(d, extra={stem + ".trellis": ("I16", (4, 16), b"\0" * 128), stem + ".signs": ("F16", (0, 256), b"")})
            with self.assertRaises(S.ConvertError) as cm:
                E.DenseView(E.Exl3Checkpoint(d))
            self.assertIn(stem + ".trellis", str(cm.exception))
            self.assertIn("0 rings", str(cm.exception))


class ConvertDispatchTest(unittest.TestCase):
    def run_convert(self, *args):
        return subprocess.run([sys.executable, str(Path(convert.__file__)), *args], capture_output=True, text=True)

    def test_exl3_with_another_operation_is_refused_before_it_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "ck").mkdir()
            base, out = t / "base.basalt", t / "out.basalt"
            base.write_bytes(b"")
            for other in (["--requant-dense-q6k", str(base)], ["--verify", str(base), "--gguf", str(base)],
                          ["--into", str(base), "--undo-dir", str(t / "u"), "--roll-back"],
                          ["--into", str(base), "--undo-dir", str(t / "u"), "--dspark", str(base)],
                          ["--dspark", str(base), "--gguf", str(base)], ["--dfly", str(base), "--nvfp4"],
                          ["--mlp-nvfp4"], ["--experts-mxfp8", "1"]):
                r = self.run_convert(*other, "--out", str(out), "--exl3", str(t / "ck"))
                self.assertEqual(r.returncode, 2, other)
                self.assertIn("--exl3 takes", r.stderr, other)
                self.assertFalse(out.exists() or list(t.glob("*.partial")))
            self.assertEqual(base.read_bytes(), b"")


class NgramFromBaseFlagTest(unittest.TestCase):
    def test_it_needs_exl3(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = subprocess.run([sys.executable, str(Path(convert.__file__)), "--ngram-from-base", "--sections-from", "b", "--out",
                                str(Path(tmp) / "o")], capture_output=True, text=True)
            self.assertEqual(r.returncode, 2)
            self.assertIn("--ngram-from-base needs --exl3", r.stderr)


class MetaTest(unittest.TestCase):
    def test_the_replaced_sections_provenance_is_dropped(self):
        base = {"format": 2, "name": "n", "checkpoint": {"dir": "x"}, "exl3": {"dir": "y"}, "sections_from": {"path": "z"},
                "dense_requant": {"to": "Q6_K", "tensors": ["a"]}, "mtp": {"layers": [1]}, "license": {}, "dspark": {}}
        self.assertEqual(convert.exl3_meta(base), {k: base[k] for k in ("format", "name", "mtp", "license", "dspark")})



if __name__ == "__main__":
    unittest.main()
