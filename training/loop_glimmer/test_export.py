"""CPU unit tests for the v3 `gated_workspace` adapter export (training/loop_glimmer/export.py).

Run from the repo root:
    /home/robert/venvs/muse-glimmer/bin/python -m unittest training.loop_glimmer.test_export -v

The names, shapes and JSON fields are mirrored from the reader's own test, tests/models/museglimmer/
loop_ckpt_test.cpp (kCoreLb, kCoreLe, kCl, kEmbd, kQd, kKd, kFf, the workspace_entry / mixer tensor lists,
the 7+1 kLoopTargetNames and the metadata() JSON), and from src/model/loop/checkpoint.cpp
(read_v3_gated_workspace) for the refusals.  Tiny dims throughout; nothing is loaded from the 30B pack.
"""

from __future__ import annotations

if __package__ in (None, ""):  # `unittest discover -s training/loop_glimmer`
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "training.loop_glimmer"

import copy
import json
import os
import tempfile
import unittest

import torch
from safetensors.torch import load_file

from .config import LoopConfig, TARGET_NAMES
from .export import (
    ExportRefusal,
    adapter_tensors,
    checkpoint_json,
    checkpoint_summary,
    export_adapter,
    expected_shapes,
    load_export,
    loop_config_json,
    validate_checkpoint,
)
from .mirror import LoopAdapter
from .test_mirror import tiny_cfg

# ---- the reader's expectations, mirrored from tests/models/museglimmer/loop_ckpt_test.cpp -------------------

K_LAYERS = 52
K_EMBD = 6656
K_QD = 4096  # 32 query heads of 128
K_KD = 256  # 2 kv heads of 128
K_FF = 19968
K_CORE_LB = 18
K_CORE_LE = 34
K_CL = K_CORE_LE - K_CORE_LB
K_MIXER_LAYERS = (19, 23, 27, 31)
K_ALPHA = 2.0  # fold scale alpha / rank at rank 16 (lora_alpha 32)

# kLoopTargetNames (include/basalt/models/museglimmer/loop_hooks.hpp:32-35); the 8th is the optional gate.
K_LOOP_TARGET_NAMES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
    "self_attn.gate",
)
# loop_model_spec widths (src/models/museglimmer/loop/hooks.cpp:36-39), full-size model
K_TARGET_DIMS = {
    "self_attn.q_proj": (K_EMBD, K_QD),
    "self_attn.k_proj": (K_EMBD, K_KD),
    "self_attn.v_proj": (K_EMBD, K_KD),
    "self_attn.o_proj": (K_QD, K_EMBD),
    "mlp.gate_proj": (K_EMBD, K_FF),
    "mlp.up_proj": (K_EMBD, K_FF),
    "mlp.down_proj": (K_FF, K_EMBD),
    "self_attn.gate": (K_EMBD, K_QD),
}
# the workspace_entry tensors of loop_ckpt_test.cpp's tensors()
K_ENTRY_TENSORS = (
    "workspace_entry.norm_s.weight",
    "workspace_entry.norm_a.weight",
    "workspace_entry.entry_a",
    "workspace_entry.entry_b",
    "workspace_entry.g_state_base",
    "workspace_entry.g_mix_base",
    "workspace_entry.g_state_pass",
    "workspace_entry.g_state_rem",
    "workspace_entry.g_mix_pass",
    "workspace_entry.g_mix_rem",
)
# the mixer's tensors: core_steps.<i>.mixer.<suffix> (loop_ckpt_test.cpp tensors())
K_MIXER_SUFFIXES = (
    "norm.weight",
    "mix_a",
    "mix_b",
    "gamma",
    "delta_kappa",
    "gamma_pass",
    "gamma_rem",
    "dkappa_pass",
    "dkappa_rem",
)
# four tensors per (core visit j, target) LoRA table
K_LORA_SUFFIXES = ("lora_a", "lora_b", "pass_delta", "rem_delta")

# the loop_config keys of loop_ckpt_test.cpp metadata()
K_METADATA_KEYS = {
    "mode",
    "core_start",
    "core_end",
    "num_passes",
    "max_passes",
    "max_trained_passes",
    "hc_count",
    "hidden_size",
    "entry_rank",
    "mixer_rank",
    "lora_alpha",
    "coda_lora_layers",
    "per_pass_conditioning",
    "delta_rms_match",
    "loop_cd_omega",
    "loop_cd_ref",
    "loop_cd_rms_match",
    "loop_cd_rms_mode",
    "s_hat_mode",
    "mixer_source",
    "mixer_layers",
}

# plan 4.2, the v1 adapter's loop_config (full-size)
PLAN_4_2_LOOP_CONFIG = {
    "mode": "gated_workspace",
    "core_start": 18,
    "core_end": 34,
    "coda_lora_layers": 0,
    "num_passes": 2,
    "max_passes": 2,
    "max_trained_passes": 2,
    "hidden_size": 6656,
    "hc_count": 1,
    "entry_rank": 32,
    "mixer_rank": 32,
    "lora_alpha": 32,
    "per_pass_conditioning": True,
    "delta_rms_match": True,
    "loop_cd_omega": 0,
    "loop_cd_ref": "first",
    "loop_cd_rms_match": True,
    "loop_cd_rms_mode": "per_stream",
    "s_hat_mode": "rms_match",
    "mixer_source": "core_exit",
    "mixer_layers": [19, 23, 27, 31],
}


def expected_names_shapes(cfg: LoopConfig, include_gate: bool = False) -> dict:
    """Every tensor name and shape the reader expects for an adapter of `cfg` (7 targets, or 8 with the gate)."""
    H = cfg.n_embd
    S = cfg.max_passes - 1
    r = cfg.lora_rank
    targets = TARGET_NAMES if include_gate else TARGET_NAMES[:7]
    dims = cfg.target_dims()
    out = {
        "workspace_entry.norm_s.weight": (H,),
        "workspace_entry.norm_a.weight": (H,),
        "workspace_entry.entry_a": (cfg.entry_rank, 2 * H),
        "workspace_entry.entry_b": (H, cfg.entry_rank),
        "workspace_entry.g_state_base": (H,),
        "workspace_entry.g_mix_base": (H,),
        "workspace_entry.g_state_pass": (S, H),
        "workspace_entry.g_state_rem": (S, H),
        "workspace_entry.g_mix_pass": (S, H),
        "workspace_entry.g_mix_rem": (S, H),
    }
    for layer in cfg.mixer_layers:
        p = f"core_steps.{layer - cfg.core_start}.mixer."
        out[p + "norm.weight"] = (H,)
        out[p + "mix_a"] = (cfg.mixer_rank, H)
        out[p + "mix_b"] = (H, cfg.mixer_rank)
        out[p + "gamma"] = (H,)
        out[p + "delta_kappa"] = (H,)
        out[p + "gamma_pass"] = (S, H)
        out[p + "gamma_rem"] = (S, H)
        out[p + "dkappa_pass"] = (S, H)
        out[p + "dkappa_rem"] = (S, H)
    for j in range(cfg.core_len):
        for t in targets:
            t_in, t_out = dims[t]
            p = f"core_steps.{j}.layer.{t}."
            out[p + "lora_a"] = (r, t_in)
            out[p + "lora_b"] = (t_out, r)
            out[p + "pass_delta"] = (S, r)
            out[p + "rem_delta"] = (S, r)
    return out


def fold_gate(base, pass_row=None, rem_row=None, tanh_it=True):
    """src/model/loop/schedule.cpp fold_gate: tanh(base + pass_row + rem_row) in double."""

    def one(x, y=None, z=None):
        v = x.double()
        if y is not None:
            v = v + y.double()
        if z is not None:
            v = v + z.double()
        return torch.tanh(v).float() if tanh_it else v.float()

    return one(base, pass_row, rem_row)


def fold_lora_b(b, pass_delta=None, rem_delta=None, alpha=32.0):
    """src/model/loop/schedule.cpp fold_lora_b: B (1 + pass_delta + rem_delta) * alpha / rank per rank row.

    `b` is [out, rank]; the gate is per rank column k.
    """
    rank = b.shape[1]
    gate = torch.ones(rank, dtype=torch.float64)
    if pass_delta is not None:
        gate = gate + pass_delta.double().reshape(rank)
    if rem_delta is not None:
        gate = gate + rem_delta.double().reshape(rank)
    return (b.double() * gate[None, :] * (alpha / rank)).float()


class _TinyExport:
    """A tiny valid export: the adapter, its JSON and its tensors."""

    def __init__(self, include_gate: bool = False, seed: int = 0):
        torch.manual_seed(seed)
        self.cfg = tiny_cfg()
        self.adapter = LoopAdapter(self.cfg, include_gate=include_gate)
        self.meta = checkpoint_json(self.cfg)
        self.tensors = adapter_tensors(self.adapter)

    def copy(self):
        return copy.deepcopy(self.meta), dict(self.tensors)


class JsonTests(unittest.TestCase):
    def test_v1_loop_config_matches_plan_4_2(self):
        cfg = LoopConfig()
        meta = checkpoint_json(cfg)
        self.assertEqual(meta["version"], 3)
        self.assertEqual(meta["T_max"], 2)
        self.assertEqual(meta["loop_config"], PLAN_4_2_LOOP_CONFIG)
        self.assertEqual(set(meta["loop_config"]), K_METADATA_KEYS)
        # the reader's types: integer version, boolean flags, a number alpha
        self.assertIs(type(meta["version"]), int)
        self.assertIsInstance(meta["T_max"], int)
        self.assertIsInstance(meta["loop_config"]["lora_alpha"], (int, float))
        for k in ("per_pass_conditioning", "delta_rms_match", "loop_cd_rms_match"):
            self.assertIs(meta["loop_config"][k], True)
        self.assertEqual(loop_config_json(cfg), PLAN_4_2_LOOP_CONFIG)

    def test_default_config_is_the_v1_adapter(self):
        cfg = LoopConfig()
        self.assertEqual(cfg.n_layers, K_LAYERS)
        self.assertEqual((cfg.core_start, cfg.core_end), (K_CORE_LB, K_CORE_LE))
        self.assertEqual(cfg.core_len, K_CL)
        self.assertEqual(cfg.mixer_layers, K_MIXER_LAYERS)
        self.assertEqual(cfg.max_passes - 1, 1)  # n_slots -> one row per *_pass/*_rem table
        self.assertEqual(cfg.max_trained_passes, 2)
        self.assertEqual(cfg.lora_alpha, 32.0)
        self.assertEqual(cfg.lora_alpha / cfg.lora_rank, K_ALPHA)
        self.assertEqual(TARGET_NAMES, K_LOOP_TARGET_NAMES)
        self.assertEqual(cfg.target_dims(), K_TARGET_DIMS)

    def test_export_tables_mirror_the_reader_constants(self):
        from . import export as E

        self.assertEqual(tuple("workspace_entry." + s for s in E.ENTRY_SUFFIXES), K_ENTRY_TENSORS)
        self.assertEqual(tuple(E.MIXER_SUFFIXES), K_MIXER_SUFFIXES)
        self.assertEqual(tuple(E.LORA_SUFFIXES), K_LORA_SUFFIXES)
        self.assertEqual(E.SCHEMA_VERSION, 3)
        self.assertEqual(E.SCHEMA_MODE, "gated_workspace")
        self.assertEqual((E.MIN_CORE_LB, E.MAX_CORE_LE, E.HC_COUNT), (4, 48, 1))
        self.assertEqual(E.MODEL.n_embd, K_EMBD)


class ExportTests(unittest.TestCase):
    def test_export_writes_reader_container(self):
        e = _TinyExport()
        with tempfile.TemporaryDirectory() as d:
            stem = os.path.join(d, "adapter")
            res = export_adapter(e.adapter, stem)
            self.assertEqual(os.path.basename(res.safetensors), "adapter.safetensors")
            self.assertEqual(os.path.basename(res.json), "adapter.json")
            self.assertEqual(sorted(os.listdir(d)), ["adapter.json", "adapter.safetensors"])
            meta, ts = load_export(stem)
            self.assertEqual(meta, e.meta)
            self.assertEqual(set(ts), set(e.tensors))
            for name, t in ts.items():
                self.assertEqual(t.dtype, torch.float32, name)  # F32 masters, no rounding
                self.assertTrue(torch.equal(t, e.tensors[name]), name)
            # the reader's acceptance check and summary line (checkpoint.cpp:540-550)
            f = validate_checkpoint(meta, ts, e.cfg)
            self.assertEqual(f["mixers"], list(K_MIXER_LAYERS))
            self.assertEqual(res.summary, checkpoint_summary(meta, ts, e.cfg))
            self.assertIn("v3 gated_workspace, T=2 of 2 trained, core [18,34), coda 0, 4 mixers", res.summary)

    def test_exported_names_and_shapes_tiny(self):
        e = _TinyExport()
        want = expected_names_shapes(e.cfg)
        self.assertEqual(set(e.tensors), set(want))
        self.assertEqual(len(e.tensors), 10 + 4 * 9 + 16 * 7 * 4)  # 494
        for name, shape in want.items():
            self.assertEqual(tuple(e.tensors[name].shape), shape, name)
            self.assertEqual(e.tensors[name].dtype, torch.float32, name)
        # validate_checkpoint (the reader's check) passes on exactly these
        validate_checkpoint(e.meta, e.tensors, e.cfg)

    def test_expected_shapes_full_size(self):
        cfg = LoopConfig()
        meta = checkpoint_json(cfg)
        shapes = expected_shapes(meta, cfg)
        self.assertEqual(shapes["workspace_entry.entry_a"], (32, 2 * K_EMBD))  # [32, 13312]
        self.assertEqual(shapes["workspace_entry.entry_b"], (K_EMBD, 32))
        self.assertEqual(shapes["workspace_entry.g_state_pass"], (1, K_EMBD))
        self.assertEqual(shapes["workspace_entry.norm_s.weight"], (K_EMBD,))
        for i in (1, 5, 9, 13):  # layers 19, 23, 27, 31
            p = f"core_steps.{i}.mixer."
            self.assertEqual(shapes[p + "mix_a"], (32, K_EMBD))
            self.assertEqual(shapes[p + "mix_b"], (K_EMBD, 32))
            self.assertEqual(shapes[p + "gamma"], (K_EMBD,))
            self.assertEqual(shapes[p + "dkappa_pass"], (1, K_EMBD))

    def test_full_size_lora_shapes(self):
        """plan 4.3's target width table at the real model's dims (names/shapes from the reader's spec)."""
        cfg = LoopConfig()
        t = K_QD
        # build just the name->shape map the export would produce, without allocating the 122 MiB adapter:
        want = expected_names_shapes(cfg)
        self.assertEqual(len(want), 494)
        self.assertEqual(want["core_steps.0.layer.self_attn.q_proj.lora_a"], (16, K_EMBD))
        self.assertEqual(want["core_steps.0.layer.self_attn.q_proj.lora_b"], (K_QD, 16))
        self.assertEqual(want["core_steps.0.layer.self_attn.k_proj.lora_b"], (K_KD, 16))
        self.assertEqual(want["core_steps.0.layer.self_attn.o_proj.lora_a"], (16, K_QD))
        self.assertEqual(want["core_steps.0.layer.mlp.gate_proj.lora_b"], (K_FF, 16))
        self.assertEqual(want["core_steps.0.layer.mlp.up_proj.lora_b"], (K_FF, 16))
        self.assertEqual(want["core_steps.0.layer.mlp.down_proj.lora_a"], (16, K_FF))
        self.assertEqual(want["core_steps.15.layer.mlp.down_proj.pass_delta"], (1, 16))
        self.assertEqual(want["core_steps.15.layer.self_attn.v_proj.rem_delta"], (1, 16))
        self.assertNotIn("core_steps.0.layer.self_attn.gate.lora_a", want)
        del t

    def test_raw_parameters_are_not_folded(self):
        e = _TinyExport()
        a = e.adapter
        with torch.no_grad():
            a.entry.g_state_base.fill_(0.9)
            a.entry.g_state_pass.fill_(0.2)
            a.entry.g_state_rem.fill_(-0.1)
            a.entry.g_state_pass[0, 0] = 0.35
            m = a.mixers["19"]
            m.gamma.fill_(0.4)
            m.gamma_pass.fill_(0.15)
            m.delta_kappa.fill_(-0.3)
            m.dkappa_rem.fill_(0.05)
            lora = a.lora_module(0, "self_attn.q_proj")
            lora.lora_b.fill_(0.5)
            lora.pass_delta.fill_(0.25)
            lora.rem_delta.fill_(-0.125)
            for i in range(a.cfg.core_len):
                for t in a.targets:
                    a.lora_module(i, t).lora_b.fill_(0.5)
        ts = adapter_tensors(a)
        # the file carries the raw bases and rows: tanh(0.9 + 0.2 - 0.1) != 0.9, and 1 + 0.25 - 0.125 is not applied
        self.assertTrue(torch.equal(ts["workspace_entry.g_state_base"], a.entry.g_state_base.detach()))
        self.assertTrue(torch.equal(ts["workspace_entry.g_state_pass"], a.entry.g_state_pass.detach()))
        self.assertAlmostEqual(float(ts["workspace_entry.g_state_pass"][0, 0]), 0.35, places=6)
        self.assertTrue(torch.equal(ts["core_steps.1.mixer.gamma"], a.mixers["19"].gamma.detach()))
        self.assertTrue(torch.equal(ts["core_steps.1.mixer.dkappa_rem"], a.mixers["19"].dkappa_rem.detach()))
        self.assertEqual(float(ts["core_steps.0.layer.self_attn.q_proj.lora_b"][0, 0]), 0.5)
        self.assertAlmostEqual(float(ts["core_steps.0.layer.self_attn.q_proj.pass_delta"][0, 0]), 0.25, places=6)
        self.assertAlmostEqual(float(ts["core_steps.0.layer.self_attn.q_proj.rem_delta"][0, 0]), -0.125, places=6)
        summary = checkpoint_summary(e.meta, ts, e.cfg)
        self.assertEqual(
            summary,
            "v3 gated_workspace, T=2 of 2 trained, core [18,34), coda 0, 4 mixers, 112 LoRA tables, 0 zero",
        )

    def test_reader_fold_of_the_export_equals_the_mirror(self):
        """plan 4.6 item 3: the folds the reader computes from the raw export are the mirror's own numbers."""
        e = _TinyExport(seed=3)
        a = e.adapter
        with torch.no_grad():
            a.entry.g_state_base.normal_(0.0, 0.3)
            a.entry.g_state_pass.normal_(0.0, 0.3)
            a.entry.g_state_rem.normal_(0.0, 0.3)
            a.entry.g_mix_base.normal_(0.0, 0.3)
            a.entry.g_mix_pass.normal_(0.0, 0.3)
            a.entry.g_mix_rem.normal_(0.0, 0.3)
            for m in a.mixers.values():
                m.gamma.normal_(0.0, 0.2)
                m.gamma_pass.normal_(0.0, 0.2)
                m.gamma_rem.normal_(0.0, 0.2)
                m.delta_kappa.normal_(0.0, 0.2)
                m.dkappa_pass.normal_(0.0, 0.2)
                m.dkappa_rem.normal_(0.0, 0.2)
            for i in range(a.cfg.core_len):
                for t in a.targets:
                    mod = a.lora_module(i, t)
                    mod.lora_b.normal_(0.0, 0.1)
                    mod.pass_delta.normal_(0.0, 0.2)
                    mod.rem_delta.normal_(0.0, 0.2)
        ts = adapter_tensors(a)
        S = a.cfg.max_passes - 1
        self.assertEqual(S, 1)
        self.assertEqual(a.cfg.lora_alpha / a.cfg.lora_rank, K_ALPHA)  # fold scale 32 / 16 = 2.0
        # entry gates, pi = 0, ri = 0
        gs = fold_gate(ts["workspace_entry.g_state_base"],
                       ts["workspace_entry.g_state_pass"][0], ts["workspace_entry.g_state_rem"][0])
        want_gs = torch.tanh(a.entry.g_state_base + a.entry.g_state_pass[0] + a.entry.g_state_rem[0])
        self.assertTrue(torch.allclose(gs, want_gs, atol=1e-6, rtol=1e-6))
        gm = fold_gate(ts["workspace_entry.g_mix_base"],
                       ts["workspace_entry.g_mix_pass"][0], ts["workspace_entry.g_mix_rem"][0])
        want_gm = torch.tanh(a.entry.g_mix_base + a.entry.g_mix_pass[0] + a.entry.g_mix_rem[0])
        self.assertTrue(torch.allclose(gm, want_gm, atol=1e-6, rtol=1e-6))
        # mixer gates
        for layer in a.cfg.mixer_layers:
            p = f"core_steps.{layer - a.cfg.core_start}.mixer."
            m = a.mixers[str(layer)]
            g = fold_gate(ts[p + "gamma"], ts[p + "gamma_pass"][0], ts[p + "gamma_rem"][0])
            dk = fold_gate(ts[p + "delta_kappa"], ts[p + "dkappa_pass"][0], ts[p + "dkappa_rem"][0])
            self.assertTrue(torch.allclose(g, torch.tanh(m.gamma + m.gamma_pass[0] + m.gamma_rem[0]),
                                           atol=1e-6, rtol=1e-6))
            self.assertTrue(torch.allclose(dk, torch.tanh(m.delta_kappa + m.dkappa_pass[0] + m.dkappa_rem[0]),
                                           atol=1e-6, rtol=1e-6))
        # LoRA B: the reader's folded B is what the mirror's delta applies (y = x B_folded^T == LoRA delta)
        for target in a.targets:
            t_in, _t_out = a.cfg.target_dims()[target]
            x = torch.randn(5, t_in)
            p = f"core_steps.0.layer.{target}."
            b_f = fold_lora_b(ts[p + "lora_b"], ts[p + "pass_delta"][0], ts[p + "rem_delta"][0],
                              alpha=a.cfg.lora_alpha)
            # the reader's folded B is what the mirror's delta applies: (A x) B_folded^T == LoRA delta
            h = x @ ts[p + "lora_a"].t()
            y_reader = h @ b_f.t()
            y_mirror = a.lora_module(0, target).delta(x, 0, 0)
            self.assertTrue(torch.allclose(y_reader, y_mirror, atol=1e-5, rtol=1e-5), target)

    def test_optional_eighth_target(self):
        e = _TinyExport(include_gate=True)
        self.assertEqual(len(e.tensors), 10 + 4 * 9 + 16 * 8 * 4)  # 558
        want = expected_names_shapes(e.cfg, include_gate=True)
        self.assertEqual(set(e.tensors), set(want))
        for name, shape in want.items():
            self.assertEqual(tuple(e.tensors[name].shape), shape, name)
        validate_checkpoint(e.meta, e.tensors, e.cfg)
        a = e.adapter
        with torch.no_grad():
            for i in range(a.cfg.core_len):
                a.lora_module(i, "self_attn.gate").lora_b.fill_(0.25)
                for t in a.targets[:7]:
                    a.lora_module(i, t).lora_b.fill_(0.25)
        summary = checkpoint_summary(e.meta, adapter_tensors(a), e.cfg)
        self.assertIn("128 LoRA tables, 0 zero", summary)

    def test_zero_lora_pairs_are_counted(self):
        e = _TinyExport()
        a = e.adapter
        with torch.no_grad():
            a.lora_module(3, "mlp.up_proj").lora_b.fill_(0.5)
        summary = checkpoint_summary(e.meta, adapter_tensors(a), e.cfg)
        # one nonzero table -> T-1 = 1 table, 111 zero pairs
        self.assertIn("1 LoRA tables, 111 zero", summary)

    def test_summary_one_pass_is_the_base_path(self):
        """Checkpoint::summary at T=1 (checkpoint.cpp:545-549)."""
        e = _TinyExport()
        m = copy.deepcopy(e.meta)
        m["loop_config"]["num_passes"] = 1
        summary = checkpoint_summary(m, e.tensors, e.cfg)
        self.assertEqual(summary, "v3 gated_workspace, T=1: the base path; 112 zero LoRA pairs validated")

    def test_export_refuses_bad_targets_and_leaves_no_files(self):
        e = _TinyExport()
        e.adapter.targets = TARGET_NAMES[:6]
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ExportRefusal):
                export_adapter(e.adapter, os.path.join(d, "adapter"))
            self.assertEqual(os.listdir(d), [])


class RefusalTests(unittest.TestCase):
    """Every refusal of plan 4.5 (and checkpoint.cpp's read_v3_gated_workspace) names its item."""

    def setUp(self):
        self.e = _TinyExport()
        self.meta = copy.deepcopy(self.e.meta)
        self.ts = dict(self.e.tensors)
        self.cfg = self.e.cfg

    def refuse(self, text, meta=None, ts=None):
        m = self.meta if meta is None else meta
        t = self.ts if ts is None else ts
        with self.assertRaises(ExportRefusal) as cm:
            validate_checkpoint(m, t, self.cfg)
        self.assertIn(text, str(cm.exception))

    def lc(self):
        return self.meta["loop_config"]

    # ---- JSON fields

    def test_missing_loop_config(self):
        self.refuse("loop_config is missing", meta={"version": 3})

    def test_unsupported_schema(self):
        m = copy.deepcopy(self.meta)
        m["version"] = 2
        self.refuse("schema version 2 mode 'gated_workspace' is not supported", meta=m)
        m = copy.deepcopy(self.meta)
        m["loop_config"]["mode"] = "dense"
        self.refuse("schema version 3 mode 'dense' is not supported", meta=m)

    def test_missing_required_numbers(self):
        for key in ("core_start", "core_end", "num_passes", "max_passes", "coda_lora_layers",
                    "entry_rank", "mixer_rank", "lora_alpha", "loop_cd_omega"):
            m = copy.deepcopy(self.meta)
            del m["loop_config"][key]
            with self.subTest(key=key):
                self.refuse(f"loop_config.{key} is missing", meta=m)

    def test_missing_required_booleans(self):
        for key in ("per_pass_conditioning", "loop_cd_rms_match"):
            m = copy.deepcopy(self.meta)
            del m["loop_config"][key]
            with self.subTest(key=key):
                self.refuse(f"loop_config.{key} must be a boolean", meta=m)

    def test_delta_rms_match_false(self):
        self.lc()["delta_rms_match"] = False
        self.refuse("delta_rms_match=false is not supported by schema v3")

    def test_loop_cd_omega(self):
        self.lc()["loop_cd_omega"] = 0.5
        self.refuse("LoopCD guidance (loop_cd_omega != 0) is not supported")

    def test_core_outside_the_model_bounds(self):
        for cs, ce in ((2, 40), (18, 50), (20, 20), (0, 34)):
            m = copy.deepcopy(self.meta)
            m["loop_config"]["core_start"], m["loop_config"]["core_end"] = cs, ce
            with self.subTest(core=(cs, ce)):
                self.refuse("must lie in [4, 48)", meta=m)

    def test_coda_past_the_model(self):
        self.lc()["coda_lora_layers"] = 25
        self.refuse("coda_lora_layers runs past the model")

    def test_hidden_size_and_hc_count(self):
        self.lc()["hidden_size"] = 25
        self.refuse("hidden_size 25 / hc_count 1 do not match the model's 24 / 1")
        m = copy.deepcopy(self.meta)
        m["loop_config"]["hc_count"] = 2
        self.refuse("do not match the model's", meta=m)

    def test_mixer_layers(self):
        for ml in ([23, 19, 27, 31], [19, 19, 27, 31], [17], [34], [19, 23, 27, 35]):
            m = copy.deepcopy(self.meta)
            m["loop_config"]["mixer_layers"] = ml
            with self.subTest(mixer_layers=ml):
                self.refuse("mixer_layers must be unique increasing physical layers inside the core", meta=m)

    def test_t_max_and_passes(self):
        m = copy.deepcopy(self.meta)
        m["T_max"] = 3
        self.refuse("T_max, num_passes and max_trained_passes are inconsistent", meta=m)
        m = copy.deepcopy(self.meta)
        m["loop_config"]["max_trained_passes"] = 1
        self.refuse("T_max, num_passes and max_trained_passes are inconsistent", meta=m)
        m = copy.deepcopy(self.meta)
        m["loop_config"]["num_passes"] = 3
        self.refuse("T_max, num_passes and max_trained_passes are inconsistent", meta=m)

    def test_ranks_and_alpha(self):
        self.lc()["entry_rank"] = 3
        self.refuse("workspace_entry.entry_a rank does not match entry_rank", meta=copy.deepcopy(self.meta))
        m = copy.deepcopy(self.e.meta)
        m["loop_config"]["mixer_rank"] = 3
        self.refuse("mix_a rank does not match mixer_rank", meta=m)
        m = copy.deepcopy(self.e.meta)
        m["loop_config"]["lora_alpha"] = 0
        self.refuse("lora_alpha must be positive", meta=m)
        m = copy.deepcopy(self.e.meta)
        m["loop_config"]["max_passes"] = 1
        self.refuse("max_passes must be 2..64", meta=m)

    def test_pass_row_width_follows_max_passes(self):
        """max_passes 3 -> two rows; the export's [1, width] tables are then refused by name."""
        m = copy.deepcopy(self.e.meta)
        m["loop_config"]["max_passes"] = 3
        with self.assertRaises(ExportRefusal) as cm:
            validate_checkpoint(m, self.ts, self.cfg)
        self.assertIn("workspace_entry.g_state_pass", str(cm.exception))
        self.assertIn("must be [2,", str(cm.exception))

    # ---- tensor names and values

    def test_unexpected_tensor(self):
        ts = dict(self.ts)
        ts["core_steps.0.layer.self_attn.q_proj.extra"] = torch.zeros(1)
        self.refuse("unexpected tensor core_steps.0.layer.self_attn.q_proj.extra", ts=ts)
        ts = dict(self.ts)
        ts["core_steps.16.layer.self_attn.q_proj.lora_a"] = torch.zeros(4, self.cfg.n_embd)
        self.refuse("unexpected tensor core_steps.16.layer.self_attn.q_proj.lora_a", ts=ts)
        ts = dict(self.ts)
        ts["core_steps.01.layer.self_attn.q_proj.lora_a"] = ts["core_steps.1.layer.self_attn.q_proj.lora_a"]
        self.refuse("unexpected tensor core_steps.01.layer.self_attn.q_proj.lora_a", ts=ts)
        ts = dict(self.ts)
        ts["workspace_entry.g_state_rows"] = torch.zeros(1)
        self.refuse("unexpected tensor workspace_entry.g_state_rows", ts=ts)

    def test_mixer_on_a_layer_that_is_not_a_mixer(self):
        ts = dict(self.ts)
        for sfx in K_MIXER_SUFFIXES:
            ts["core_steps.2.mixer." + sfx] = self.ts["core_steps.1.mixer." + sfx]
        self.refuse("unexpected tensor core_steps.2.mixer.", ts=ts)

    def test_coda_tensor_with_zero_coda_layers(self):
        ts = dict(self.ts)
        ts["coda.0.self_attn.q_proj.lora_a"] = torch.zeros(self.cfg.lora_rank, self.cfg.n_embd)
        ts["coda.0.self_attn.q_proj.lora_b"] = torch.zeros(self.cfg.qd, self.cfg.lora_rank)
        self.refuse("unexpected tensor coda.0.self_attn.q_proj.lora_a", ts=ts)

    def test_dflash_bridges_are_not_written(self):
        """The reader reads and discards dflash_bridges.*; the export does not write them (the drafter is Phase 6)."""
        ts = dict(self.ts)
        ts["dflash_bridges.0.a"] = torch.zeros(4, 4)
        self.refuse("dflash_bridges.0.a is a dflash_bridges tensor", ts=ts)

    def test_missing_tensors(self):
        for name in ("workspace_entry.g_mix_rem", "core_steps.1.mixer.gamma",
                     "core_steps.0.layer.self_attn.o_proj.pass_delta",
                     "core_steps.0.layer.mlp.down_proj.lora_b"):
            ts = dict(self.ts)
            del ts[name]
            with self.subTest(name=name):
                self.refuse(name, ts=ts)

    def test_wrong_shape(self):
        ts = dict(self.ts)
        ts["workspace_entry.entry_b"] = torch.zeros(self.cfg.n_embd, self.cfg.entry_rank + 1)
        self.refuse("workspace_entry.entry_b must be [24, 4], got [24, 5]", ts=ts)
        ts = dict(self.ts)
        ts["core_steps.0.layer.self_attn.k_proj.lora_b"] = torch.zeros(self.cfg.kd + 4, self.cfg.lora_rank)
        self.refuse("core_steps.0.layer.self_attn.k_proj.lora_b must be [4, 4]", ts=ts)
        ts = dict(self.ts)
        ts["core_steps.0.layer.self_attn.q_proj.pass_delta"] = torch.zeros(1, self.cfg.lora_rank + 1)
        self.refuse("core_steps.0.layer.self_attn.q_proj.pass_delta must be [1, 4]", ts=ts)

    def test_non_finite(self):
        ts = dict(self.ts)
        b = ts["core_steps.0.layer.self_attn.q_proj.lora_b"].clone()
        b[0, 0] = float("nan")
        ts["core_steps.0.layer.self_attn.q_proj.lora_b"] = b
        self.refuse("core_steps.0.layer.self_attn.q_proj.lora_b contains non-finite values", ts=ts)
        ts = dict(self.ts)
        b = ts["workspace_entry.norm_s.weight"].clone()
        b[1] = float("inf")
        ts["workspace_entry.norm_s.weight"] = b
        self.refuse("workspace_entry.norm_s.weight contains non-finite values", ts=ts)

    def test_dtype(self):
        for bad in (torch.float64, torch.int32, torch.int64):
            ts = dict(self.ts)
            ts["workspace_entry.g_state_base"] = ts["workspace_entry.g_state_base"].to(bad)
            with self.subTest(dtype=bad):
                self.refuse("workspace_entry.g_state_base is", ts=ts)
        # the reader accepts BF16 and F16 as well
        ts = dict(self.ts)
        ts["workspace_entry.g_state_base"] = ts["workspace_entry.g_state_base"].to(torch.bfloat16)
        validate_checkpoint(self.meta, ts, self.cfg)

    def test_lora_rank_bounds(self):
        """The reader takes each table's rank from dim0(lora_a), 1..4096 (checkpoint.cpp:486-488)."""
        for r in (0, 4097):
            ts = dict(self.ts)
            p = "core_steps.0.layer.self_attn.q_proj."
            ts[p + "lora_a"] = torch.zeros(r, self.cfg.n_embd)
            ts[p + "lora_b"] = torch.zeros(self.cfg.qd, r)
            ts[p + "pass_delta"] = torch.zeros(1, r)
            ts[p + "rem_delta"] = torch.zeros(1, r)
            with self.subTest(rank=r):
                self.refuse(f"{p}lora_a has an invalid rank", ts=ts)
        # a rank other than lora_rank is legal: it is read from the table itself
        ts = dict(self.ts)
        p = "core_steps.0.layer.self_attn.q_proj."
        r = 8
        ts[p + "lora_a"] = torch.zeros(r, self.cfg.n_embd)
        ts[p + "lora_b"] = torch.zeros(self.cfg.qd, r)
        ts[p + "pass_delta"] = torch.zeros(1, r)
        ts[p + "rem_delta"] = torch.zeros(1, r)
        validate_checkpoint(self.meta, ts, self.cfg)

    def test_pass_delta_compared_with_rem_delta(self):
        ts = dict(self.ts)
        del ts["core_steps.0.layer.self_attn.q_proj.rem_delta"]
        self.refuse("core_steps.0.layer.self_attn.q_proj.pass_delta and rem_delta come together", ts=ts)
        ts = dict(self.ts)
        del ts["core_steps.0.layer.self_attn.q_proj.pass_delta"]
        self.refuse("core_steps.0.layer.self_attn.q_proj.pass_delta and rem_delta come together", ts=ts)

    def test_delta_without_its_lora(self):
        ts = dict(self.ts)
        p = "core_steps.0.layer.self_attn.q_proj."
        del ts[p + "lora_a"]
        del ts[p + "lora_b"]
        self.refuse(f"{p}*_delta without its LoRA", ts=ts)

    def test_lora_b_without_lora_a(self):
        ts = dict(self.ts)
        del ts["core_steps.0.layer.self_attn.q_proj.lora_a"]
        self.refuse("core_steps.0.layer.self_attn.q_proj.lora_a is missing", ts=ts)


if __name__ == "__main__":
    unittest.main()
