"""NemoChonk GGUF conventions and mixed gateless expert layout."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import mistral5_gguf as G
import checkpoint_mistral5 as M
from checkpoint_experts import mxfp4_rows
from gguf_reader import GGML_TYPES, TensorInfo
from gguf_writer import GGUFWriter
from model_file import ModelFile
import test_checkpoint_mistral5 as T


class MistralGGUFTest(unittest.TestCase):
    def test_gdp_updates(self):
        for width in (1, 64, 128):
            x = np.arange(24 * 3 * width * 4).reshape(24, 3, width, 4)
            src = x.transpose(1, 0, 2, 3).reshape(-1, 4)
            np.testing.assert_array_equal(G.head_major(src, 24, 3), x.reshape(-1, 4))

    def test_folded_streams(self):
        def sigmoid(x):
            return 1 / (1 + np.exp(-x))

        x = np.array([-3., 1., 0.])
        for role, factor in (("read", 1), ("write", 2)):
            np.testing.assert_allclose(G.residual_logits(factor * sigmoid(x), role, 0.1), x, atol=1e-6)
        retain = np.diag(1 - 0.1 * sigmoid(-x)).astype(np.float16)
        y = G.residual_logits(retain.astype(np.float32), "retain", 0.1)
        np.testing.assert_allclose(1 - 0.1 * sigmoid(-y), retain.diagonal(), atol=1e-6)
        retain[1, 2] = 1
        with self.assertRaises(M.S.ConvertError):
            G.residual_logits(retain, "retain", 0.1)

    def test_native_layout(self):
        # Native up/down combinations in the six Unsloth Nano GGUFs and the fork's mixed packs.
        pairs = [(17, 21), (17, 17),
                 (11, 10), (11, 18), (11, 22), (16, 17), (16, 19), (16, 22),
                 (17, 16), (17, 18), (17, 19), (17, 22),
                 (18, 10), (18, 17), (18, 18), (18, 21), (18, 22), (18, 39),
                 (21, 10), (21, 18), (21, 21), (22, 21), (22, 22), (39, 18),
                 (39, 21), (39, 22), (39, 39),
                 (19, 16), (16, 16), (10, 11), (11, 12), (12, 14)]
        g = SimpleNamespace(latent=256, ff_exp=256, n_expert=2, moe=list(range(0, 2 * len(pairs), 2)), mtp=None)
        src = G.Source.__new__(G.Source)
        src.used = set()
        src.block, src.tensors = [i for i in range(len(pairs)) for _ in range(2)], {}
        expected = bytearray()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "rows"
            with p.open("wb") as f:
                for i, (up, down) in enumerate(pairs):
                    matrices = []
                    for role, fmt in (("up", up), ("down", down)):
                        name = f"blk.{i}.ffn_{role}_exps.weight"
                        t = TensorInfo(name, [256, 256, 2, 1], fmt, GGML_TYPES[fmt], f.tell())
                        src.tensors[name] = (str(p), t.offset, t)
                        rows = [bytes([i * 4 + len(matrices) * 2 + e]) * (t.expected_bytes() // 2) for e in range(2)]
                        f.write(b"".join(rows))
                        matrices.append(rows)
                    for pair in zip(*matrices):
                        expected.extend(b"".join(pair))
            plan = G.Experts(None, g, src)
            self.assertEqual(b"".join(M._job(j) for j in plan.jobs()), expected)
            self.assertEqual(plan.total, len(expected))
            self.assertIn(b"0 17 21 0 47104", plan.layout_text())
            self.assertIn(b"1 17 17 94208 37888", plan.layout_text())
            with self.assertRaises(M.S.ConvertError):
                src.need("blk.0.ffn_up_exps.weight", [2, 256, 512])

    @T.needs_regex
    def test_converts_a_gguf(self):
        self.converts(drafter=0)

    @T.needs_regex
    def test_converts_a_gguf_with_the_drafter_as_its_last_block(self):
        self.converts(drafter=1)

    def converts(self, drafter):
        prm = T.params() | {"hybrid_layer_pattern": "ME*EM-"}   # a GGUF block is a mixer and the MLP after it
        g = M.Geometry(prm)
        src = G.Source.__new__(G.Source)
        src.used = set()
        src.block, asked = [0, 0, 1, 1, 2, 2], {}

        def need(name, shape):
            asked[name] = shape
            return "", 0, TensorInfo(name, list(reversed(shape)), 0, GGML_TYPES[0], 0)
        src.need = need
        G.Plan(T.Recorder(prm), g, True, src)
        rng = np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            hf, gguf, out = d / "hf", d / "mini.gguf", d / "mini.basalt"
            T.make_release(hf, rng, prm)
            ck = M.Checkpoint(hf)
            names = {"mtp": [n for n in ck.t if n.startswith("mtp_")], "vision": [n for n in ck.t if not n.startswith(("mtp_", "layers."))]}
            for part, ns in names.items():
                T.write_safetensors(hf / f"{part}.safetensors", {
                    n: (ck.t[n][2], np.frombuffer(ck.raw(n), {"BF16": "<u2", "F32": "<f4", "U8": "u1"}[ck.t[n][2]])
                        .reshape(ck.t[n][3])) for n in ns})
            w = GGUFWriter()
            w.add("general.architecture", "nemochonk")
            for key, value in {
                "block_count": 3, "embedding_length": g.n_embd, "expert_count": g.n_expert, "expert_used_count": g.top_k,
                "moe_latent_size": g.latent, "attention.head_count": g.n_head, "attention.head_count_kv": [0, 1, 0],
                "expert_feed_forward_length": [g.ff_exp, g.ff_exp, 0], "feed_forward_length": [0, 0, g.ff],
                "ssm.group_count": g.gdp_heads, "ssm.conv_kernel": g.gdp_conv, "hyper_connection.count": 3,
                "router_bias_space": "score",
            }.items():
                if drafter and key == "block_count":
                    value += drafter
                elif drafter and isinstance(value, list):
                    value = [*value, 7]
                w.add("nemochonk." + key, value, "array:u32" if isinstance(value, list) else "u32" if isinstance(value, int) else None)
            w.add("tokenizer.ggml.tokens", M.model_kv(ck, g, "mini", True)["tokenizer.ggml.tokens"], "array:string")
            src_x = {}
            for name, shape in asked.items():
                if "_mix" in name:
                    x = 0.95 * np.eye(3)
                elif "hc_" in name:
                    x = np.full(shape, 0.5)
                else:
                    x = rng.normal(0, 0.02, size=shape)
                    x = -np.abs(x) - 1 if "ssm_a.w" in name else x
                src_x[name] = x.astype("<f4")
                w.add_raw(name, list(reversed(shape)), "F32", src_x[name].tobytes())
            experts = {}
            for b in (0, 1):
                for role, rows, cols in (("up", g.ff_exp, g.latent), ("down", g.latent, g.ff_exp)):
                    data = rng.integers(0, 100, g.n_expert * rows * G.R.row_bytes("MXFP4", cols), dtype=np.uint8)
                    experts[b, role] = data.reshape(g.n_expert, -1)
                    w.add_raw(f"blk.{b}.ffn_{role}_exps.weight", [cols, rows, g.n_expert], "MXFP4", data.tobytes())
            if drafter:
                w.add("nemochonk.nextn_predict_layers", drafter, "u32")
                w.add_raw("blk.3.attn_q.weight", [4, 2], "F32", bytes(32))
            w.write(gguf)
            r = subprocess.run([sys.executable, str(Path(__file__).with_name("convert.py")), "--gguf", str(gguf), "--hf-dir",
                                str(hf), "--out", str(out), "--workers", "2"], capture_output=True, text=True, check=False, timeout=60)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            pack = ModelFile(str(out))
            want = b"".join(np.concatenate((experts[b, "up"], experts[b, "down"]), axis=1).tobytes() for b in (0, 1))
            for e in range(g.n_expert):
                for role, rows, cols in (("w1", g.ff_exp, g.latent), ("w2", g.latent, g.ff_exp)):
                    n = f"mtp_layers.0.experts.{e}.{role}.weight"
                    want += mxfp4_rows(np.frombuffer(ck.raw(n), np.uint8).reshape(rows, cols // 2),
                                       np.frombuffer(ck.raw(n + "_scale"), np.uint8).reshape(rows, cols // 32)).tobytes()
            self.assertEqual(pack.read("experts"), want)
            blob = len(want) // (3 * g.n_expert)
            self.assertEqual(pack.read("experts.layout").decode().splitlines()[1:],
                             [f"{i} 39 39 {i * g.n_expert * blob} {blob}" for i in range(3)])
            meta = json.loads(pack.read("meta"))
            data = pack.read("gguf")

            def stored(name):
                t = meta["tensors"][name]
                return data[t["offset"]:t["offset"] + t["bytes"]]

            def heads_first(name):   # the GGUF has a head's rows per update, the pack an update's rows per head
                x = src_x[f"blk.0.{name}.weight"]
                n = len(x) // (g.gdp_heads * g.gdp_n)
                return np.concatenate([x[(s * g.gdp_heads + h) * n:][:n] for h in range(g.gdp_heads) for s in range(g.gdp_n)])
            q, k, v, gate = src_x["blk.0.attn_q.weight"], heads_first("attn_k"), heads_first("attn_v"), src_x["blk.0.attn_gate.weight"]
            self.assertEqual(stored("blk.0.gdp_in"), M.mxfp8_scaled(np.concatenate((q, k, v, gate)), None))
            self.assertEqual(stored("blk.0.gdp_a_log"), np.log(-src_x["blk.0.ssm_a.weight"]).astype("<f4").tobytes())
            mix = [n for n in meta["tensors"] if n.startswith("blk.") and n.endswith("retain")]
            logits = np.frombuffer(stored(mix[0]), "<f4")
            np.testing.assert_allclose(logits, 0, atol=1e-5)   # 0.95 kept of at most 0.1 forgotten: the middle
            reads = [n for n in meta["tensors"] if n.startswith("blk.") and n.endswith("_write")]
            np.testing.assert_allclose(np.frombuffer(stored(reads[0]), "<f4"), np.log(0.25 / 0.75), rtol=1e-5)
            self.assertIn("gguf", meta["checkpoint"])
            self.assertEqual([s["path"] for s in meta["sources"]], ["mtp.safetensors", "vision.safetensors", "mini.gguf"])

    def test_direct_sidecars_and_text_only(self):
        prm = T.params() | {"hybrid_layer_pattern": "ME*EM-"}
        g = M.Geometry(prm)
        with tempfile.TemporaryDirectory() as tmp:
            base, mtp, vision = [Path(tmp) / (n + ".gguf") for n in ("main", "mtp", "vision")]
            writers = [GGUFWriter() for _ in range(3)]
            for w, arch in zip(writers, ("nemochonk", "nemochonk", "clip")):
                w.add("general.architecture", arch)
            writers[0].add("general.file_type", 23, "u32")
            for key, value in {
                "block_count": 3, "embedding_length": 128, "expert_count": 4, "expert_used_count": 2,
                "moe_latent_size": 64, "attention.head_count": 2, "attention.head_count_kv": [0, 1, 0],
                "expert_feed_forward_length": [128, 128, 0], "feed_forward_length": [0, 0, 128],
                "ssm.group_count": 2, "ssm.conv_kernel": 4, "hyper_connection.count": 3, "router_bias_space": "score",
            }.items():
                writers[0].add("nemochonk." + key, value, "array:u32" if isinstance(value, list) else
                               "u32" if isinstance(value, int) else None)

            def record(i):
                def need(name, shape):
                    kind = "F32"
                    if "_exps." in name:
                        kind = "MXFP4"
                    elif i == 1 and len(shape) == 2 and not name.endswith(("gate_inp.weight", "indexer.proj.weight")):
                        kind = "Q8_0"
                    elif i == 2 and len(shape) == 2 and name != "mm.patch_merger.weight":
                        kind = "BF16"
                    value = {"attn_q": 1, "attn_k": 2, "attn_v": 3}.get(name.split(".")[-2], 4)
                    if kind == "MXFP4":
                        data = bytes([5 if "_up_" in name else 6]) * (int(np.prod(shape)) // 32 * 17)
                    else:
                        x = np.full(shape, value, dtype="<f4")
                        data = (G.R.f32_to_bf16(x).tobytes() if kind == "BF16" else
                                M.S.q8_0(x) if kind == "Q8_0" else x.tobytes())
                    writers[i].add_raw(name, list(reversed(shape)), kind, data)
                    return "", 0, TensorInfo(name, list(reversed(shape)), 39 if kind == "MXFP4" else 0, kind, 0)
                return SimpleNamespace(need=need, block=[0, 0, 1, 1, 2, 2])

            main, draft, proj = map(record, range(3))
            G.Plan(T.Recorder(prm), g, True, main, draft, proj)
            G.Experts(None, g, main, draft)
            for name in ("token_embd.weight", "output.weight"):
                draft.need(name, [g.vocab, g.n_embd])
            proj.need("v.token_embd.img_break", [g.n_embd])
            for writer, path in zip(writers, (base, mtp, vision)):
                writer.write(path)

            with patch.object(G, "nano_params", return_value=prm), patch.object(G, "nano_tokenizer", return_value={}):
                ck, plan, experts, _, kv = G.direct([base], vision, mtp, None)
                self.assertEqual(ck.files, [base, vision, mtp])
                self.assertEqual(kv["general.file_type"], 23)
                self.assertEqual(kv["mistral5.nextn_depth"], 3)
                self.assertEqual(kv["mistral5.vision.block_count"], 2)
                self.assertEqual(experts.layers[-1][1:3], (39, 39))
                blob = M._job(list(experts.jobs())[-1])
                half = g.ff_exp * g.latent // 32 * 17
                self.assertEqual(blob, (bytes([5]) * half + bytes([6]) * half) * g.n_expert)
                jobs = {name: fn for name, _, _, fn, _ in plan.items}
                def read(name):
                    return b"".join(M._job(job) for job in plan.mx_jobs(jobs[name]))
                qkv = np.repeat([1, 2, 3], 128 * 128).astype("<f4")
                self.assertEqual(read("v.blk.0.attn_qkv"), G.R.f32_to_bf16(qkv).tobytes())
                self.assertEqual(len(read("mtp.eh_proj")), M.Plan.type_bytes("MXFP8", [128, 256]))
                self.assertEqual(read("mtp.idx_kw")[-14 * 128 * 2:], bytes(14 * 128 * 2))
                with self.assertRaisesRegex(M.S.ConvertError, "expected clip"):
                    G.direct([base], mtp, vision, None)
                with self.assertRaisesRegex(M.S.ConvertError, "missing GGUF tensor"):
                    G.direct([base], vision, base, None)

            text = {k: v for k, v in prm.items() if k not in ("vision_encoder", "mtp")}
            with patch.object(G, "nano_params", return_value=text), patch.object(G, "nano_tokenizer", return_value={}):
                _, plan, experts, _, kv = G.direct([base], None, None, None)
                self.assertEqual(len(experts.layers), 2)
                self.assertFalse(any(item[0].startswith(("v.", "mtp.")) for item in plan.items))
                self.assertEqual(kv["mistral5.nextn_predict_layers"], 0)

    def test_bad_direct_inputs(self):
        with self.assertRaisesRegex(M.S.ConvertError, "tokenizer.ggml.pre"):
            G.nano_tokenizer({"tokenizer.ggml.model": "gpt2"})
        bad = SimpleNamespace(tensors={"blk.40.ffn_up_exps.weight": ("", 0, SimpleNamespace(type_name="Q8_0"))})
        with self.assertRaisesRegex(M.S.ConvertError, "expected MXFP4"):
            G.check_sidecars(None, bad, None, None)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "invalid.gguf"
            path.write_bytes(b"GGUF")
            with self.assertRaisesRegex(M.S.ConvertError, "invalid GGUF header"):
                G.Source([path])
            w = GGUFWriter()
            w.add("general.architecture", "nemochonk")
            w.add_raw("output.weight", [2, 4], "F32", bytes(32))
            w.write(path)
            with self.assertRaisesRegex(M.S.ConvertError, "GGUF shape"):
                G.Source([path]).need("output.weight", [2, 4])
            with self.assertRaisesRegex(M.S.ConvertError, "vocab_size"):
                G.direct([path], None, None, None)

    def test_capability_and_cli(self):
        here = Path(__file__).parent
        caps = json.loads((here / "gguf_capabilities.json").read_text())
        self.assertEqual(caps["nemochonk"], dict(mmproj=True, drafter=True, needs_hf_dir=False))
        self.assertRegex((here / "convert.py").read_text(encoding="utf-8"),
                         r"convert.py --gguf NEMOCHONK\S* --mmproj \S+ --drafter \S+ --out")

    def test_components(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "params.json").write_text("{}")
            (d / "tekken.json").write_text("{}")
            parts = [d / "mtp.safetensors", d / "vision.safetensors"]
            T.write_safetensors(parts[0], {"a": ("U8", np.zeros(4, np.uint8))})
            with self.assertRaisesRegex(M.S.ConvertError, "missing component"):
                M.Checkpoint(d, parts)
            T.write_safetensors(parts[1], {"a": ("U8", np.zeros(4, np.uint8))})
            with self.assertRaisesRegex(M.S.ConvertError, "duplicate tensor a"):
                M.Checkpoint(d, parts)

    def test_split_source(self):
        g = SimpleNamespace(pattern="ME", n_embd=256, n_expert=2, top_k=1, latent=256, n_head=1,
                            ff_exp=256, ff=256, gdp_heads=1, gdp_conv=4, moe=[0], mtp=None)
        metadata = {"block_count": 1, "embedding_length": 256, "expert_count": 2, "expert_used_count": 1,
                    "moe_latent_size": 256, "attention.head_count": 1, "attention.head_count_kv": [0],
                    "expert_feed_forward_length": [256], "feed_forward_length": [0], "ssm.group_count": 1,
                    "ssm.conv_kernel": 4, "hyper_connection.count": 3, "router_bias_space": "score"}
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for i, role in enumerate(("up", "down")):
                w = GGUFWriter()
                w.add("split.no", i, "u32")
                w.add("split.count", 2, "u32")
                w.add("split.tensors.count", 2, "u32")
                if i == 0:
                    w.add("general.architecture", "nemochonk")
                    for key, value in metadata.items():
                        fmt = "array:u32" if isinstance(value, list) else "u32" if isinstance(value, int) else None
                        w.add("nemochonk." + key, value, fmt)
                data = bytes([i + 1]) * (2 * 256 * G.R.row_bytes("MXFP4", 256))
                w.add_raw(f"blk.0.ffn_{role}_exps.weight", [256, 256, 2, 1], "MXFP4", data)
                path = Path(directory) / f"tiny-{i+1:05d}-of-00002.gguf"
                w.write(path)
                paths.append(path)
            source = G.Source(M.S.expand_shards(paths[0]), g)
            jobs = G.Experts(None, g, source).jobs()
            self.assertEqual(M._job(next(jobs)), (bytes([1]) * 34816 + bytes([2]) * 34816) * 2)
            for bad in (paths[:1], paths[::-1]):
                with self.assertRaises(M.S.ConvertError):
                    G.Source(bad, g)
            paths[1].write_bytes(paths[1].read_bytes()[:-64])
            with self.assertRaisesRegex(M.S.ConvertError, "truncated"):
                G.Source(paths, g)

    def test_dense_formats(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "matrix"
            x = np.zeros((3, 256), dtype=np.float32)
            for fmt in ("F32", "F16", "BF16", "Q8_0", "Q6_K", "Q5_K", "Q4_K", "IQ4_XS"):
                with self.subTest(fmt=fmt):
                    path.write_bytes(bytes(3 * G.R.row_bytes(fmt, 256)))
                    # Q6_K decodes a zero block to negative zero. BF16 preserves its sign.
                    bf16 = G.dense_job((str(path), 0, fmt, 256, 3, "BF16", 0, 0))
                    np.testing.assert_array_equal(M.bf16_to_f32(bf16, x.shape), x)
                    mx = G.dense_job((str(path), 0, fmt, 256, 3, "MXFP8", 0, 0))
                    self.assertEqual(mx, M.mxfp8_scaled(x, None))

    def test_unsupported_expert(self):
        g = SimpleNamespace(latent=256, ff_exp=256, n_expert=2, moe=[0], mtp=None)
        src = G.Source.__new__(G.Source)
        src.used = set()
        name = "blk.0.ffn_up_exps.weight"
        src.block, src.tensors = [0], {name: ("", 0, TensorInfo(name, [256, 256, 2], 0, "F32", 0))}
        with self.assertRaisesRegex(M.S.ConvertError, "unsupported expert type F32"):
            G.Experts(None, g, src)
