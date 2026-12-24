"""CPU unit tests for the loop_glimmer mirror (tiny dims, no GPU, no data).

Run from the repo root:
    /home/robert/venvs/muse-glimmer/bin/python -m unittest training.loop_glimmer.test_mirror -v
"""

from __future__ import annotations

if __package__ in (None, ""):  # `unittest discover -s training/loop_glimmer`
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "training.loop_glimmer"

import math
import unittest
from dataclasses import replace

import torch

from .config import LoopConfig, REQUIRED_TARGETS, TARGET_NAMES
from .mirror import (
    LayerWeights,
    LoopAdapter,
    LoopState,
    Visit,
    project_down,
    project_o,
    project_visit_layer,
    qgkv_slices,
    run_visit,
    visit_list,
)
from .modules import (
    EPS,
    CrossPassMixer,
    LoRALinear,
    WorkspaceEntry,
    adapter_tensor_shapes,
    grms,
    rms_of,
    ste_bf16,
    straight_through,
)


def tiny_cfg(**overrides) -> LoopConfig:
    """52 layers + tiny widths so the 68-visit schedule and all shapes still hold."""
    base = dict(
        n_layers=52,
        n_embd=24,
        n_head=3,
        n_kv=1,
        hd=4,
        n_ff=32,
        core_start=18,
        core_end=34,
        num_passes=2,
        max_passes=2,
        max_trained_passes=2,
        lora_rank=4,
        lora_alpha=8.0,
        entry_rank=4,
        mixer_rank=4,
    )
    base.update(overrides)
    return LoopConfig(**base)


class ConfigTests(unittest.TestCase):
    def test_default_config_matches_contract(self):
        cfg = LoopConfig()
        self.assertEqual(cfg.n_layers, 52)
        self.assertEqual(cfg.n_embd, 6656)
        self.assertEqual((cfg.n_head, cfg.n_kv, cfg.hd), (32, 2, 128))
        self.assertEqual(cfg.n_ff, 19968)
        self.assertEqual((cfg.core_start, cfg.core_end), (18, 34))
        self.assertEqual(cfg.core_len, 16)
        self.assertEqual(cfg.num_passes, 2)
        self.assertEqual(cfg.mixer_layers, (19, 23, 27, 31))
        self.assertEqual(len(cfg.mixer_widths), 4)
        self.assertTrue(all(w == 6656 for w in cfg.mixer_widths))
        self.assertEqual(cfg.n_slots, 1)
        self.assertEqual(cfg.max_slot, 0)
        self.assertEqual(cfg.loop_cd_omega, 0.0)
        self.assertAlmostEqual(cfg.fan_in_scale, 1.0 / math.sqrt(2.0))

    def test_target_names_and_dims_match_loop_hooks(self):
        cfg = LoopConfig()
        self.assertEqual(
            TARGET_NAMES,
            (
                "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "self_attn.gate",
            ),
        )
        self.assertEqual(REQUIRED_TARGETS, 7)
        dims = cfg.target_dims()
        self.assertEqual(dims["self_attn.q_proj"], (6656, 4096))
        self.assertEqual(dims["self_attn.k_proj"], (6656, 256))
        self.assertEqual(dims["self_attn.v_proj"], (6656, 256))
        self.assertEqual(dims["self_attn.o_proj"], (4096, 6656))
        self.assertEqual(dims["mlp.gate_proj"], (6656, 19968))
        self.assertEqual(dims["mlp.up_proj"], (6656, 19968))
        self.assertEqual(dims["mlp.down_proj"], (19968, 6656))
        self.assertEqual(dims["self_attn.gate"], (6656, 4096))

    def test_qgkv_slice_offsets(self):
        cfg = LoopConfig()
        sl = {t: (o, w) for t, o, w in qgkv_slices(cfg)}
        self.assertEqual(sl["self_attn.q_proj"], (0, 4096))
        self.assertEqual(sl["self_attn.gate"], (4096, 4096))
        self.assertEqual(sl["self_attn.k_proj"], (8192, 256))
        self.assertEqual(sl["self_attn.v_proj"], (8448, 256))

    def test_config_refuses_contract_violations(self):
        with self.assertRaises(ValueError):
            LoopConfig(loop_cd_omega=0.5)
        with self.assertRaises(ValueError):
            LoopConfig(delta_rms_match=False)
        with self.assertRaises(ValueError):
            LoopConfig(mixer_layers=(19, 19, 27, 31))
        with self.assertRaises(ValueError):
            LoopConfig(mixer_layers=(19, 23, 35))
        with self.assertRaises(ValueError):
            LoopConfig(core_start=2)


class ScheduleTests(unittest.TestCase):
    def test_visit_count_t2_is_68(self):
        cfg = tiny_cfg()
        visits = visit_list(cfg)
        self.assertEqual(len(visits), 52 + 16)
        # a stage holding the whole core runs its extra pass: [0, 34) = 34 + 16 visits
        self.assertEqual(len(visit_list(cfg, 0, cfg.core_end)), 34 + 16)
        self.assertEqual(len(visit_list(cfg, cfg.core_end, cfg.n_layers)), 18)

    def test_visit_flags_and_kv_slots(self):
        cfg = tiny_cfg()
        visits = visit_list(cfg)
        p0 = [v for v in visits if v.pass_no == 0 and v.layer < cfg.core_end]
        p1 = [v for v in visits if v.pass_no == 1]
        self.assertEqual([v.layer for v in p0], list(range(34)))
        # anchor saved entering layer 18 on pass 0; M saved after layer 33
        anchors = [v.layer for v in p0 if v.save_anchor]
        self.assertEqual(anchors, [18])
        self.assertEqual([v.layer for v in p0 if v.save_mprev], [33])
        # pass 1: core visits 18..33, entry on 18, mixers on 19/23/27/31, per-visit slots 52..67
        self.assertEqual([v.layer for v in p1], list(range(18, 34)))
        self.assertTrue(p1[0].entry)
        self.assertFalse(any(v.entry for v in p1[1:]))
        self.assertEqual([v.layer for v in p1 if v.mixer >= 0], [19, 23, 27, 31])
        self.assertEqual([v.lora for v in p1], list(range(16)))
        self.assertEqual([v.kv_slot for v in p1], list(range(52, 68)))
        for v in p1:
            self.assertEqual(v.mixer >= 0, cfg.has_mixer(v.layer))
            self.assertTrue(v.final)
        self.assertFalse(any(v.entry or v.lora >= 0 or v.mixer >= 0 for v in p0))
        # coda runs once
        coda = [v for v in visits if v.layer >= 34]
        self.assertEqual([v.layer for v in coda], list(range(34, 52)))
        self.assertTrue(all(v.lora == -1 and v.kv_slot == v.layer for v in coda))

    def test_visit_count_t3(self):
        cfg = tiny_cfg(num_passes=3, max_passes=3, max_trained_passes=3)
        visits = visit_list(cfg)
        self.assertEqual(len(visits), 52 + 32)
        p2 = [v for v in visits if v.pass_no == 2]
        self.assertEqual(len(p2), 16)
        self.assertEqual([v.kv_slot for v in p2], list(range(68, 84)))
        self.assertEqual([v.lora for v in p2], list(range(16, 32)))


class ModuleTests(unittest.TestCase):
    def test_lora_init_and_zero_b_is_identity(self):
        torch.manual_seed(0)
        lora = LoRALinear(10, 7, rank=4, alpha=8.0, n_slots=1, max_slot=0,
                          base_weight=torch.randn(7, 10))
        self.assertTrue(torch.equal(lora.lora_b, torch.zeros(7, 4)))
        x = torch.randn(5, 10)
        y = lora(x, 0, 0)
        ref = x @ lora.base_weight.t()
        self.assertTrue(torch.equal(y, ref))
        self.assertEqual(lora.scale, 2.0)

    def test_lora_delta_equals_direct_fp32_reference(self):
        torch.manual_seed(1)
        lora = LoRALinear(12, 9, rank=4, alpha=8.0, n_slots=1, max_slot=0)
        with torch.no_grad():
            lora.lora_a.normal_(0, 0.2)
            lora.lora_b.normal_(0, 0.2)
            lora.pass_delta.fill_(0.125)
            lora.rem_delta.fill_(-0.25)
        x = torch.randn(6, 12)
        a, b = lora.lora_a.detach(), lora.lora_b.detach()
        gate = 1.0 + lora.pass_delta[0] + lora.rem_delta[0]
        ref = (((x @ a.t()) * gate) @ b.t()) * (8.0 / 4.0)
        out = lora.delta(x, 0, 0)
        self.assertTrue(torch.allclose(out, ref, atol=1e-6, rtol=1e-5))
        y = lora(x, 0, 0)
        self.assertTrue(torch.allclose(y, ref, atol=1e-6, rtol=1e-5))

    def test_entry_formula_and_zero_init_identity(self):
        torch.manual_seed(2)
        H, r = 16, 4
        e = WorkspaceEntry(H, rank=r, n_slots=1, max_slot=0)
        anchor = torch.randn(3, H)
        mprev = torch.randn(3, H)
        out0 = e(anchor, mprev, 0, 0)
        self.assertTrue(torch.equal(out0, anchor))

        with torch.no_grad():
            for p in e.parameters():
                p.normal_(0, 0.05)
        anchor = torch.randn(3, H)
        mprev = torch.randn(3, H)
        ns = grms(mprev, e.norm_s)
        na = grms(anchor, e.norm_a)
        a_rms = torch.sqrt((anchor.pow(2).mean(-1, keepdim=True) + EPS))
        delta = torch.cat([ns, na], -1) @ e.entry_a.t() @ e.entry_b.t()
        s_rms = rms_of(ns)
        d_rms = rms_of(delta)
        gs = torch.tanh(e.g_state_base + e.g_state_pass[0] + e.g_state_rem[0])
        gm = torch.tanh(e.g_mix_base + e.g_mix_pass[0] + e.g_mix_rem[0])
        ref = anchor + gs * (ns * (a_rms / s_rms) - anchor) + gm * (delta * (a_rms / d_rms))
        self.assertTrue(torch.allclose(e(anchor, mprev, 0, 0), ref, atol=1e-6, rtol=1e-5))

    def test_mixer_formula_and_zero_init_identity(self):
        torch.manual_seed(3)
        H, r = 16, 4
        m = CrossPassMixer(H, rank=r, n_slots=1, max_slot=0)
        R = torch.randn(3, H)
        mm = torch.randn(3, H)
        self.assertTrue(torch.equal(m(R, mm, 0, 0), R))

        with torch.no_grad():
            for p in m.parameters():
                p.normal_(0, 0.05)
        R = torch.randn(3, H)
        mm = torch.randn(3, H)
        u = grms(mm, m.norm)
        delta = (u @ m.mix_a.t()) @ m.mix_b.t()
        x_rms = rms_of(R)
        d_rms = rms_of(delta)
        g = torch.tanh(m.gamma + m.gamma_pass[0] + m.gamma_rem[0])
        dk = torch.tanh(m.delta_kappa + m.dkappa_pass[0] + m.dkappa_rem[0])
        ref = R + dk * R + g * (delta * (x_rms / d_rms))
        self.assertTrue(torch.allclose(m(R, mm, 0, 0), ref, atol=1e-6, rtol=1e-5))

    def test_adapter_tensor_shapes(self):
        cfg = LoopConfig()
        shapes = adapter_tensor_shapes(cfg)
        self.assertEqual(len(shapes), 494)
        self.assertEqual(len(adapter_tensor_shapes(cfg, include_gate=True)), 558)
        self.assertEqual(shapes["workspace_entry.entry_a"], (32, 13312))
        self.assertEqual(shapes["workspace_entry.entry_b"], (6656, 32))
        self.assertEqual(shapes["workspace_entry.g_state_pass"], (1, 6656))
        self.assertEqual(shapes["core_steps.1.mixer.mix_a"], (32, 6656))
        self.assertEqual(shapes["core_steps.13.mixer.dkappa_rem"], (1, 6656))
        p = "core_steps.0.layer.self_attn.q_proj."
        self.assertEqual(shapes[p + "lora_a"], (16, 6656))
        self.assertEqual(shapes[p + "lora_b"], (4096, 16))
        self.assertEqual(shapes[p + "pass_delta"], (1, 16))
        self.assertEqual(shapes["core_steps.15.layer.mlp.down_proj.lora_a"], (16, 19968))
        self.assertEqual(shapes["core_steps.15.layer.mlp.down_proj.lora_b"], (6656, 16))


class MirrorTests(unittest.TestCase):
    def _tiny_weights(self, cfg, seed=4):
        g = torch.Generator().manual_seed(seed)
        s = 0.05
        return {
            l: LayerWeights(
                qgkv=torch.randn(cfg.qgkv_out, cfg.n_embd, generator=g) * s,
                o=torch.randn(cfg.n_embd, cfg.qd, generator=g) * s,
                gate=torch.randn(cfg.n_ff, cfg.n_embd, generator=g) * s,
                up=torch.randn(cfg.n_ff, cfg.n_embd, generator=g) * s,
                down=torch.randn(cfg.n_embd, cfg.n_ff, generator=g) * s,
            )
            for l in range(cfg.n_layers)
        }

    def _tiny_layer_fn(self, cfg, weights, adapter):
        def fn(x, visit):
            w = weights[visit.layer]
            proj = project_visit_layer(x, w, visit, adapter, cfg)
            q = proj["qgkv"][:, : cfg.qd]
            attn_out = torch.tanh(q)
            o = project_o(attn_out, w, visit, adapter)
            h = torch.tanh(proj["gate"]) * proj["up"]  # SwiGLU-like
            down = project_down(h, w, visit, adapter)
            return x + 0.05 * o + 0.05 * down
        return fn

    def test_zero_init_adapter_equals_unlooped(self):
        torch.manual_seed(5)
        cfg = tiny_cfg()
        adapter = LoopAdapter(cfg)
        weights = self._tiny_weights(cfg)
        layer_fn = self._tiny_layer_fn(cfg, weights, adapter)
        x0 = torch.randn(4, cfg.n_embd)

        state = LoopState(R=x0.clone())
        for v in visit_list(cfg):
            run_visit(state, v, layer_fn, adapter, cfg)
        looped = state.R

        cfg1 = replace(cfg, num_passes=1, max_trained_passes=1)
        state1 = LoopState(R=x0.clone())
        for v in visit_list(cfg1):
            run_visit(state1, v, layer_fn, adapter, cfg1)
        unlooped = state1.R

        self.assertTrue(torch.allclose(looped, unlooped, atol=1e-6, rtol=1e-5))

    def test_project_visit_layer_applies_slice_deltas(self):
        torch.manual_seed(6)
        cfg = tiny_cfg()
        adapter = LoopAdapter(cfg)
        weights = self._tiny_weights(cfg)
        x = torch.randn(3, cfg.n_embd)
        visit = Visit(layer=19, pass_no=1, core=1, lora=1, mixer=1, final=True)

        with torch.no_grad():
            for m in adapter.loras["1"].values():
                m.lora_b.normal_(0, 0.1)
            adapter.lora_module(1, "self_attn.k_proj").pass_delta.fill_(0.5)

        proj = project_visit_layer(x, weights[19], visit, adapter, cfg)
        base = x @ weights[19].qgkv.t()
        qd, kd = cfg.qd, cfg.kd
        for target, off, width in qgkv_slices(cfg):
            if target == "self_attn.gate" and target not in adapter.targets:
                continue
            d = adapter.lora_delta(x, visit, target)
            self.assertTrue(torch.allclose(
                proj["qgkv"][:, off:off + width], base[:, off:off + width] + d,
                atol=1e-5, rtol=1e-4))
        # an unlora'd pass-0 visit has no delta at all
        v0 = Visit(layer=19, core=1)
        proj0 = project_visit_layer(x, weights[19], v0, adapter, cfg)
        self.assertTrue(torch.allclose(proj0["qgkv"], base, atol=1e-6))

    def test_gradients_reach_lora_a_and_b_through_ste(self):
        torch.manual_seed(8)
        lora = LoRALinear(8, 6, rank=4, alpha=8.0, n_slots=1, max_slot=0)
        with torch.no_grad():
            lora.lora_b.normal_(0, 0.1)
            lora.pass_delta.fill_(0.1)
            lora.rem_delta.fill_(0.2)
        x = torch.randn(5, 8)
        d = ste_bf16(lora.delta(x, 0, 0))
        loss = (d * torch.randn_like(d)).sum()
        loss.backward()
        self.assertIsNotNone(lora.lora_a.grad)
        self.assertIsNotNone(lora.lora_b.grad)
        self.assertGreater(lora.lora_a.grad.abs().sum().item(), 0.0)
        self.assertGreater(lora.lora_b.grad.abs().sum().item(), 0.0)

        # straight_through itself: forward uses the rounded value, backward is identity
        t = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        y = straight_through(t, lambda v: v.to(torch.bfloat16).to(v.dtype) * 2.0)
        y.sum().backward()
        self.assertTrue(torch.allclose(t.grad, torch.ones_like(t)))

    def test_gradients_reach_entry_and_mixer_gates_at_zero_init(self):
        torch.manual_seed(9)
        H, r = 16, 4
        e = WorkspaceEntry(H, rank=r, n_slots=1, max_slot=0)
        m = CrossPassMixer(H, rank=r, n_slots=1, max_slot=0)
        anchor = torch.randn(3, H)
        mprev = torch.randn(3, H)
        R = torch.randn(3, H)
        out_e = e(anchor, mprev, 0, 0)
        out_b = m(R, mprev, 0, 0)
        (out_e.sum() + out_b.sum()).backward()
        self.assertGreater(e.g_state_base.grad.abs().sum().item(), 0.0)
        self.assertIsNotNone(m.gamma.grad)
        self.assertIsNotNone(m.delta_kappa.grad)


if __name__ == "__main__":
    unittest.main()
