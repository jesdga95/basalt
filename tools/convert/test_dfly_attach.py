"""--dfly --into: a synthetic safetensors drafter joins a synthetic hy4flash pack; the record, the offsets, roll-back."""
import json
import math
import random
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import convert  # noqa: E402
import dfly_attach  # noqa: E402
import model_file  # noqa: E402
from model_file import ModelFile, ModelWriter, _pack_writer  # noqa: E402

CONFIG = {"text_config": {"dfly_num_hidden_layers": 2, "dfly_mask_token_id": 7, "dfly_target_kv_layers": [3, 5],
                          "dfly_target_index_layer": [3, 5], "dfly_target_index_topk": 2048,
                          "dfly_context_local_window": None, "dfly_mtp_fusion": "slot0",
                          "dfly_enable_hidden_correction": True}}


def bf16(n, seed):
    r = random.Random(seed)
    return b"".join(struct.pack("<f", r.gauss(0, 1))[2:] for _ in range(n))


def write_safetensors(path, names, extra=(), dtype="BF16"):
    head, data = {}, b""
    for i, n in enumerate(list(names) + list(extra)):
        raw = bf16(6, i)
        head[n] = {"dtype": dtype, "shape": [2, 3], "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    h = json.dumps(head).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + data)


class DflyAttachTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        self.pack = self.t / "p.basalt"
        w = ModelWriter(str(self.pack))
        w.add_bytes("dense", b"d" * 100)
        w.add_bytes("meta", json.dumps({"arch": "hy4flash", "hf_config": CONFIG, "sources": []}).encode())
        w.close()
        self.names = [dfly_attach.PREFIX + n for n in sorted(dfly_attach.wanted(2))]
        self.st = self.t / "dfly.safetensors"

    def args(self, **kw):
        d = dict(into=str(self.pack), dfly=str(self.st), undo_dir=str(self.t / "undo"), roll_back=False)
        d.update(kw)
        return type("A", (), d)()

    def test_the_file_is_stored_whole_and_each_tensor_is_found_by_its_offset(self):
        write_safetensors(self.st, self.names, extra=["model.layers.0.other"])
        before = ModelFile(str(self.pack))
        dense = before.read("dense")
        dfly_attach.add_dfly(self.args(), convert.source_record)
        m = ModelFile(str(self.pack))
        self.assertTrue(m.verify("dfly"))
        self.assertEqual(m.read("dense"), dense)
        self.assertEqual(m.read("dfly"), self.st.read_bytes())
        meta = json.loads(m.read("meta"))
        self.assertEqual(meta["sources"], [convert.source_record(self.st)])
        rec = meta["dfly2"]
        self.assertEqual((rec["layers"], rec["mask_token_id"], rec["target_kv_layers"]), (2, 7, [3, 5]))
        self.assertEqual(len(rec["tensors"]), len(self.names))
        self.assertNotIn("other", " ".join(rec["tensors"]))
        sec = m.read("dfly")
        for name, t in rec["tensors"].items():
            self.assertEqual(sec[t["offset"]:t["offset"] + t["bytes"]], bf16(6, self.names.index(dfly_attach.PREFIX + name)))
        convert.add_dspark(type("A", (), dict(into=str(self.pack), dspark=None, undo_dir=str(self.t / "undo"), roll_back=True))())
        self.assertEqual(sorted(ModelFile(str(self.pack)).names()), sorted(before.names()))

    def test_the_released_config_keeps_the_dfly_keys_at_its_top_level(self):
        write_safetensors(self.st, self.names)
        rec = dfly_attach.dfly_record(self.st, {"text_config": {}, **CONFIG["text_config"]})
        self.assertEqual((rec["layers"], rec["mask_token_id"], rec["target_index_layers"]), (2, 7, [3, 5]))

    def test_same_size_replacement_before_append_preserves_the_original_pack(self):
        write_safetensors(self.st, self.names)
        replacement = self.t / "replacement.safetensors"
        write_safetensors(replacement, reversed(self.names))
        self.assertEqual(replacement.stat().st_size, self.st.stat().st_size)
        self.assertNotEqual(dfly_attach.dfly_record(replacement, CONFIG), dfly_attach.dfly_record(self.st, CONFIG))
        original = self.pack.read_bytes()
        append = model_file.append_section

        def append_replacement(*args, **kwargs):
            replacement.replace(self.st)
            return append(*args, **kwargs)

        with mock.patch.object(model_file, "append_section", append_replacement):
            with self.assertRaisesRegex(SystemExit, "source changed during append"):
                dfly_attach.add_dfly(self.args(), convert.source_record)
        self.assertEqual(self.pack.read_bytes(), original)

    def test_source_truncation_during_preflight_preserves_the_original_pack(self):
        write_safetensors(self.st, self.names)
        original = self.pack.read_bytes()

        def truncate_after_fingerprint(path, **kwargs):
            source = convert.source_record(path, **kwargs)
            with path.open("r+b") as f:
                f.truncate(source["size"] - 1)
            return source

        with self.assertRaisesRegex(SystemExit, "DFly input changed during preflight"):
            dfly_attach.add_dfly(self.args(), truncate_after_fingerprint)
        self.assertEqual(self.pack.read_bytes(), original)
        self.assertFalse((self.t / "undo").exists())

    def test_hf_dir_leaves_the_original_dfly2_to_the_packs_own_config(self):
        write_safetensors(self.st, self.names)
        args = self.args(hf_dir=str(self.t))
        for fields in ({"dfly_mtp_fusion": "fuse012"}, {"dfly_enable_logit_correction": True, "dfly_has_own_lm_head": False}):
            (self.t / "config.json").write_text(json.dumps({**CONFIG["text_config"], **fields}))
            with self.subTest(fields=fields), self.assertRaisesRegex(SystemExit, "shared-head|disagree"):
                dfly_attach.add_dfly(args)
        self.assertFalse((self.t / "undo").exists())
        (self.t / "config.json").write_text(json.dumps(CONFIG))
        dfly_attach.add_dfly(args, convert.source_record)
        meta = json.loads(ModelFile(str(self.pack)).read("meta"))
        self.assertEqual(meta["dfly2"], dfly_attach.dfly_record(self.st, CONFIG))
        self.assertEqual([s["path"] for s in meta["sources"]], [self.st.name])

    def test_incomplete_dfly21_is_refused_before_reading_the_shard(self):
        for fields in ({"dfly_mtp_fusion": "fuse012"}, {"dfly_enable_logit_correction": True}):
            with self.subTest(fields=fields), self.assertRaisesRegex(SystemExit, "DFly2.1.*without --dfly"):
                dfly_attach.dfly_record(self.st, {**CONFIG["text_config"], **fields})

    def test_dfly21_record(self):
        layers = [25, 29, 33, 37, 41]
        cfg = dict(text_config={"hidden_size": 3072, "vocab_size": 120832}, dfly_num_hidden_layers=5,
                   dfly_target_index_layer=layers, dfly_target_kv_layers=layers, dfly_mask_token_id=120009,
                   dfly_mtp_fusion="fuse012", dfly_enable_hidden_correction=False, dfly_enable_logit_correction=True,
                   dfly_sample_from_anchor=True, dfly_confidence_head_with_lc=True, dfly_has_own_lm_head=False,
                   dfly_block_size=8, dfly_logit_correction_num_slots=7, dfly_logit_correction_rank=128,
                   dfly_logit_correction_intermediate_size=3072, dfly_attn_causal=True, dfly_enable_ihc=False)
        shapes = {"mtp_fusion.gate1": [3072], "mtp_fusion.gate2": [3072], "logit_correction.slot_scale": [7],
                  "logit_correction.down_proj.weight": [128, 3072], "logit_correction.out_proj.weight": [120832, 128],
                  "confidence_head.proj.weight": [1, 3200]}
        # Only the header is read. Leave the projection data sparse.
        def write():
            header = {}
            offset = 0
            for key in sorted(dfly_attach.wanted(5, logit=True)):
                shape = shapes.get(key, [1])
                end = offset + math.prod(shape) * 2
                header[dfly_attach.PREFIX + key] = dict(dtype="BF16", shape=shape, data_offsets=[offset, end])
                offset = end
            data = json.dumps(header).encode()
            with self.st.open("wb") as f:
                f.write(struct.pack("<Q", len(data)) + data)
                f.truncate(f.tell() + offset)

        write()
        rec = dfly_attach.dfly_record(self.st, cfg)
        self.assertEqual((rec["logit_correction_rank"], rec["vocab_size"], len(rec["tensors"])), (128, 120832, 91))
        # The INT4 target's original drafter has a separate head. An explicit matching
        # BF16 config lets the replacement use the target head without rewriting hf_config.
        target = dict(cfg, dfly_has_own_lm_head=True, dfly_lm_head_provenance={"mode": "fp8"})
        self.pack = self.t / "int4.basalt"
        writer = ModelWriter(str(self.pack))
        writer.add_bytes("meta", json.dumps({"arch": "hy4flash", "hf_config": target}).encode())
        writer.close()
        with self.assertRaisesRegex(SystemExit, "dfly_has_own_lm_head"):
            dfly_attach.add_dfly(self.args())
        path = self.t / "config.json"
        args = self.args(hf_dir=str(self.t))
        for key, value in (("dfly_target_kv_layers", [1, 2, 3, 4, 5]), ("dfly_mask_token_id", 0),
                           ("vocab_size", 42), ("dfly_has_own_lm_head", True)):
            path.write_text(json.dumps({**cfg, key: value}))
            with self.assertRaisesRegex(SystemExit, "disagree|shared-head"):
                dfly_attach.add_dfly(args)
        self.assertFalse((self.t / "undo").exists())
        path.write_text(json.dumps(cfg))
        dfly_attach.add_dfly(args, convert.source_record)
        meta = json.loads(ModelFile(str(self.pack)).read("meta"))
        self.assertEqual(meta["hf_config"], target)
        self.assertEqual(meta["dfly2"], rec)
        self.assertEqual([s["path"] for s in meta["sources"]], ["dfly/config.json", self.st.name])
        fallback = dict(cfg, dfly_use_mtp_fuse012=True)
        for key in ("dfly_mtp_fusion", "dfly_enable_hidden_correction", "dfly_confidence_head_with_lc"):
            del fallback[key]
        self.assertEqual(dfly_attach.dfly_record(self.st, fallback), rec)
        self.assertNotIn("dfly_mtp_fusion", fallback)
        for key, value in (("dfly_sample_from_anchor", False), ("dfly_logit_correction_num_slots", 6),
                           ("dfly_confidence_head_with_lc", False), ("dfly_enable_hidden_correction", True),
                           ("dfly_enable_logit_correction", 1), ("dfly_logit_correction_rank", 128.0)):
            with self.assertRaisesRegex(SystemExit, key):
                dfly_attach.dfly_record(self.st, {**cfg, key: value})
        shapes["confidence_head.proj.weight"] = [1, 3072]
        write()
        with self.assertRaisesRegex(SystemExit, "confidence_head"):
            dfly_attach.dfly_record(self.st, cfg)
        with self.assertRaisesRegex(SystemExit, "confidence_head"):
            dfly_attach.dfly_record(self.st, fallback)

    def test_cli_reports_busy_pack_without_traceback(self):
        write_safetensors(self.st, self.names)
        undo = self.t / "undo"
        cmd = [sys.executable, "-B", convert.__file__, "--dfly", str(self.st),
               "--into", str(self.pack), "--undo-dir", str(undo)]
        original = self.pack.read_bytes()
        with _pack_writer(str(self.pack)):
            busy = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        self.assertEqual(busy.returncode, 1)
        self.assertIn("pack is being modified by another writer", busy.stderr)
        self.assertNotIn("Traceback", busy.stderr)
        self.assertEqual(self.pack.read_bytes(), original)
        self.assertFalse(undo.exists())

        fresh = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        self.assertEqual(fresh.returncode, 0, fresh.stderr)
        self.assertTrue(ModelFile(str(self.pack)).verify("dfly"))

    def test_attachment_clis_report_an_in_progress_split(self):
        self.st.touch()
        (self.t / "model.safetensors").touch()
        (self.t / "config.json").write_text("{}")
        undo = self.t / "undo"
        original_size = self.pack.stat().st_size
        sync = model_file._sync
        checked = False

        def check_after_truncate(f):
            nonlocal checked
            sync(f)
            if checked or Path(f.name) != self.pack or self.pack.stat().st_size == original_size:
                return
            checked = True
            for flag, source in (("--dfly", self.st), ("--dmtp", self.t), ("--drafter", self.t),
                                 ("--dspark", self.st)):
                with self.subTest(flag=flag):
                    cmd = [sys.executable, "-B", convert.__file__, flag, str(source),
                           "--into", str(self.pack), "--undo-dir", str(undo)]
                    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
                    self.assertEqual(result.returncode, 1)
                    self.assertNotIn("Traceback", result.stderr)
                    self.assertIn("finish the active split", result.stderr)
                    self.assertIn("resplit.py", result.stderr)
                    self.assertIn("--in-place", result.stderr)
                    self.assertFalse(undo.exists())

        with mock.patch.object(model_file, "_sync", check_after_truncate):
            parts = model_file.split_in_place(str(self.pack), 2 * model_file.SECTION_ALIGN)
        self.assertTrue(checked)
        self.assertEqual(len(parts), 2)
        self.assertEqual(model_file.verify_all(parts[0]), [])

    def test_a_missing_tensor_a_wrong_dtype_and_a_second_drafter_are_refused(self):
        write_safetensors(self.st, self.names[:-1])
        with self.assertRaises(SystemExit):
            dfly_attach.add_dfly(self.args())
        write_safetensors(self.st, self.names, dtype="F32")
        with self.assertRaises(SystemExit):
            dfly_attach.add_dfly(self.args())
        self.assertFalse((self.t / "undo").exists())
        write_safetensors(self.st, self.names)
        dfly_attach.add_dfly(self.args())
        with self.assertRaises(SystemExit):
            dfly_attach.add_dfly(self.args(undo_dir=str(self.t / "undo2")))

    def test_truncated_safetensors_and_size_mismatch_are_refused(self):
        write_safetensors(self.st, self.names)
        full = self.st.read_bytes()
        # Truncated tensor payload (1 byte missing)
        self.st.write_bytes(full[:-1])
        with self.assertRaises(SystemExit):
            dfly_attach.add_dfly(self.args())
        # Truncated inside header
        self.st.write_bytes(full[:20])
        with self.assertRaises(SystemExit):
            dfly_attach.add_dfly(self.args())
        # Mismatched shape vs data_offsets byte count
        head, data = {}, b""
        for i, n in enumerate(self.names):
            raw = bf16(6, i)
            shape = [2, 4] if i == 0 else [2, 3]
            head[n] = {"dtype": "BF16", "shape": shape, "data_offsets": [len(data), len(data) + len(raw)]}
            data += raw
        h = json.dumps(head).encode()
        self.st.write_bytes(struct.pack("<Q", len(h)) + h + data)
        with self.assertRaises(SystemExit):
            dfly_attach.add_dfly(self.args())
        self.assertFalse((self.t / "undo").exists())


if __name__ == "__main__":
    unittest.main()
