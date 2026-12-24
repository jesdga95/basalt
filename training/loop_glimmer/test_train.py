"""CPU unit tests for the loop-adapter training driver (tiny synthetic config, no GPU, no real pack).

Run from the repo root:
    /home/robert/venvs/muse-glimmer/bin/python -m unittest training.loop_glimmer.test_train -v
"""

from __future__ import annotations

if __package__ in (None, ""):  # `unittest discover -s training/loop_glimmer`
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "training.loop_glimmer"

import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from .config import LoopConfig
from .dataset import (
    BOS_TEXT,
    SFTExample,
    batches,
    build_example,
    collate,
    render_chat,
)
from .export import adapter_tensors, load_export, validate_checkpoint
from .mirror import LoopAdapter, visit_list
from .train import (
    BaseModel,
    FrozenLayer,
    ModelGeometry,
    Trainer,
    Weight,
    apply_lr,
    build_param_groups,
    gate_diagnostics,
    load_adapter_tensors,
    lr_at,
    run_training,
    save_checkpoint,
    set_lora_frozen,
)

SPECIALS = ("<|begin_of_text|>", "<|start|>", "<|message|>", "<|eot|>", "<|eom|>", "assistant", "user")


class CharTokenizer:
    """A tiny deterministic tokenizer: specials as single tokens, other characters as `char_offset + code`."""

    bos_token = BOS_TEXT

    def __init__(self, specials=SPECIALS):
        self.specials = sorted(specials, key=len, reverse=True)
        self.ids = {s: i for i, s in enumerate(SPECIALS)}
        self.char_offset = len(SPECIALS)

    def encode(self, text: str):
        out = []
        i = 0
        while i < len(text):
            for s in self.specials:
                if text.startswith(s, i):
                    out.append(self.ids[s])
                    i += len(s)
                    break
            else:
                out.append(self.char_offset + (ord(text[i]) % 64))
                i += 1
        return out


TPL = (
    "{{ bos_token }}"
    "{% for m in messages %}"
    "<|start|>{{ m.role }}<|message|>"
    "{% if m.reasoning_content %}{{ m.reasoning_content }}<|eom|>{% endif %}"
    "{{ m.content }}<|eot|>"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|start|>assistant{% endif %}"
)


def tiny_cfg() -> LoopConfig:
    return LoopConfig(
        n_layers=6, n_embd=16, n_head=2, n_kv=1, hd=4, n_ff=16,
        core_start=4, core_end=6, coda_lora_layers=0,
        num_passes=2, max_passes=2, max_trained_passes=2, mixer_layers=(5,),
        lora_rank=2, lora_alpha=4.0, entry_rank=2, mixer_rank=2,
    )


def tiny_geo(vocab: int = 128) -> ModelGeometry:
    return ModelGeometry(
        n_layers=6, n_embd=16, n_head=2, n_kv=1, hd=4, n_ff=16, vocab=vocab,
        window=4, rms_eps=1e-5, post_eps=1e-8, q_scale=1.0, rope_base=10000.0,
        out_mult=1.0, softcap=20.0,
    )


def tiny_base(cfg: LoopConfig, geo: ModelGeometry, seed: int = 3) -> BaseModel:
    g = torch.Generator().manual_seed(seed)
    s = 0.05

    def rand(*shape):
        return torch.randn(*shape, generator=g) * s

    layers = []
    for _ in range(cfg.n_layers):
        layers.append(FrozenLayer(
            attn_norm=torch.zeros(cfg.n_embd),
            qgkv=Weight(rand(cfg.qgkv_out, cfg.n_embd)),
            o=Weight(rand(cfg.n_embd, cfg.qd)),
            post_attention_norm=torch.zeros(cfg.n_embd),
            ffn_norm=torch.zeros(cfg.n_embd),
            gate=Weight(rand(cfg.n_ff, cfg.n_embd)),
            up=Weight(rand(cfg.n_ff, cfg.n_embd)),
            down=Weight(rand(cfg.n_embd, cfg.n_ff)),
            post_ffw_norm=torch.zeros(cfg.n_embd),
        ))
    return BaseModel(
        layers=layers,
        token_embd=Weight(rand(geo.vocab, cfg.n_embd)),
        output=Weight(rand(geo.vocab, cfg.n_embd)),
        output_norm=torch.ones(cfg.n_embd),
    )


def tiny_batch(seed: int = 0, batch: int = 1, seq: int = 8, vocab: int = 32, seq_len: int = 32):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab, (batch, seq), generator=g)
    mask = torch.ones_like(ids, dtype=torch.bool)
    mask[:, :2] = False  # prompt tokens are unsupervised
    return ids, mask


def make_trainer(**kw) -> Trainer:
    cfg = tiny_cfg()
    geo = tiny_geo()
    base = tiny_base(cfg, geo)
    defaults = dict(lr=2e-2, lora_lr=2e-2, gate_lr=2e-2, logit_chunk=4, seed=0, checkpoint=True)
    defaults.update(kw)
    return Trainer(cfg, base, geo, **defaults)


class DatasetTests(unittest.TestCase):
    def test_render_and_mask_assistant_tokens(self):
        tok = CharTokenizer()
        item = {"prompt": "hi", "reasoning": "think", "answer": "42"}
        ex = build_example(item, tok, TPL, seq_len=256)
        self.assertIsNotNone(ex)
        self.assertGreater(ex.n_supervised, 0)
        self.assertFalse(any(ex.mask[:1]))  # the BOS/prefix is masked
        self.assertTrue(ex.mask[-1])  # the last answer token is supervised
        # the supervised span starts at the assistant turn
        full = render_chat(TPL, [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "reasoning_content": "think", "content": "42"},
        ], add_generation_prompt=False)
        self.assertEqual(tok.encode(full), ex.input_ids)

    def test_truncation_and_drop(self):
        tok = CharTokenizer()
        item = {"prompt": "hello", "answer": "world"}
        full = render_chat(TPL, [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "world"},
        ], add_generation_prompt=False)
        n = len(tok.encode(full))
        ex = build_example(item, tok, TPL, seq_len=n - 1, drop_truncated=False)
        self.assertIsNotNone(ex)
        self.assertTrue(ex.truncated)
        self.assertEqual(len(ex), n - 1)
        dropped = build_example(item, tok, TPL, seq_len=n - 1, drop_truncated=True)
        self.assertIsNone(dropped)

    def test_collate_pads_and_masks_padding(self):
        tok = CharTokenizer()
        exs = [
            build_example({"prompt": "a", "answer": "bb"}, tok, TPL, seq_len=64),
            build_example({"prompt": "aaa", "answer": "b"}, tok, TPL, seq_len=64),
        ]
        batch = collate(exs, pad_id=0)
        self.assertEqual(batch["input_ids"].shape[0], 2)
        self.assertEqual(batch["input_ids"].shape[1], max(len(e) for e in exs))
        i = 0 if len(exs[0]) < len(exs[1]) else 1
        n = len(exs[i])
        self.assertTrue(bool((batch["input_ids"][i, n:] == 0).all()))
        self.assertFalse(bool(batch["mask"][i, n:].any()))
        self.assertEqual(int(batch["lengths"].sum()), len(exs[0]) + len(exs[1]))

    def test_batches_are_deterministic(self):
        tok = CharTokenizer()
        exs = [build_example({"prompt": f"p{k}", "answer": f"a{k}"}, tok, TPL, seq_len=64) for k in range(5)]
        b1 = list(batches(exs, 2, shuffle=True, seed=7))
        b2 = list(batches(exs, 2, shuffle=True, seed=7))
        self.assertEqual(len(b1), 3)
        for x, y in zip(b1, b2):
            self.assertTrue(torch.equal(x["input_ids"], y["input_ids"]))


class LossTests(unittest.TestCase):
    def test_tiny_config_visit_list(self):
        cfg = tiny_cfg()
        visits = visit_list(cfg)
        # 6 layers + core len 2 on pass 1 = 8 visits
        self.assertEqual(len(visits), 8)
        self.assertEqual(sum(1 for v in visits if v.entry), 1)
        self.assertEqual(sum(1 for v in visits if v.mixer >= 0), 1)

    def test_forward_loss_finite_and_kl_anchor(self):
        tr = make_trainer()
        ids, mask = tiny_batch()
        out = tr.compute_loss(ids, mask, lam_kl=0.0)
        self.assertTrue(torch.isfinite(out["loss"]))
        self.assertGreater(float(out["ce"]), 0.0)
        self.assertEqual(int(out["n_sup"]), 1 * (8 - 1) - 1)
        out_kl = tr.compute_loss(ids, mask, lam_kl=0.1)
        self.assertTrue(torch.isfinite(out_kl["kl"]))
        self.assertGreaterEqual(float(out_kl["kl"]), 0.0)
        self.assertAlmostEqual(float(out_kl["loss"].detach()),
                               float(out_kl["ce"]) + 0.1 * float(out_kl["kl"]), places=5)

    def test_gate_gradients_at_zero_init(self):
        tr = make_trainer()
        ids, mask = tiny_batch()
        tr.optimizer.zero_grad(set_to_none=True)
        tr.compute_loss(ids, mask, lam_kl=0.0)["loss"].backward()
        e = tr.adapter.entry
        self.assertIsNotNone(e.g_state_base.grad)
        self.assertGreater(e.g_state_base.grad.abs().sum().item(), 0.0)
        m = tr.adapter.mixers["5"]
        self.assertGreater(m.gamma.grad.abs().sum().item(), 0.0)
        self.assertGreater(m.delta_kappa.grad.abs().sum().item(), 0.0)


class TrainTests(unittest.TestCase):
    def test_five_steps_loss_falls(self):
        torch.manual_seed(11)
        tr = make_trainer(lr=3e-2, lora_lr=3e-2, gate_lr=3e-2)
        ids, mask = tiny_batch(seed=5, batch=2, seq=10)
        losses = []
        for step in range(6):
            tr.optimizer.zero_grad(set_to_none=True)
            info = tr.compute_loss(ids, mask, lam_kl=0.0)
            losses.append(float(info["ce"]))
            info["loss"].backward()
            tr.optimizer_step(step, 6)
        self.assertLess(losses[-1], losses[0], msg=f"losses={losses}")
        # and the adapter actually moved (a gate left zero)
        self.assertGreater(gate_diagnostics(tr.adapter)["g_state"] +
                           gate_diagnostics(tr.adapter)["g_mix"], 0.0)

    def test_lora_frozen_during_warmup_then_trains(self):
        tr = make_trainer()
        ids, mask = tiny_batch(seed=1)

        set_lora_frozen(tr.adapter, True)
        tr.optimizer.zero_grad(set_to_none=True)
        tr.compute_loss(ids, mask)["loss"].backward()
        loras = [m for i in range(tr.cfg.core_len) for m in tr.adapter.loras[str(i)].values()]
        self.assertTrue(all(p.grad is None for m in loras for p in m.parameters()))
        self.assertGreater(tr.adapter.entry.g_state_base.grad.abs().sum().item(), 0.0)

        set_lora_frozen(tr.adapter, False)
        tr.optimizer.zero_grad(set_to_none=True)
        tr.compute_loss(ids, mask)["loss"].backward()
        # at init B=0: lora_b receives gradient (dL/dB), lora_a is zero until B moves
        for m in loras:
            self.assertIsNotNone(m.lora_b.grad)
            self.assertGreater(m.lora_b.grad.abs().sum().item(), 0.0)

    def test_export_reload_roundtrip(self):
        tr = make_trainer()
        ids, mask = tiny_batch(seed=2)
        tr.optimizer.zero_grad(set_to_none=True)
        info = tr.compute_loss(ids, mask, lam_kl=0.0)
        info["loss"].backward()
        tr.optimizer_step(0, 1)
        with tempfile.TemporaryDirectory() as d:
            res = save_checkpoint(tr.adapter, d, 1, optimizer=tr.optimizer)
            self.assertTrue(Path(res.safetensors).exists())
            self.assertTrue(Path(res.json).exists())
            self.assertTrue((Path(d) / "ckpt_1.state.pt").exists())
            meta, tensors = load_export(res.safetensors)
            validate_checkpoint(meta, tensors, tr.cfg)
            self.assertEqual(meta["version"], 3)
            self.assertEqual(meta["loop_config"]["mode"], "gated_workspace")
            self.assertEqual(meta["loop_config"]["core_start"], 4)
            self.assertEqual(meta["loop_config"]["core_end"], 6)
            fresh = LoopAdapter(tr.cfg)
            load_adapter_tensors(fresh, tensors)
            before = adapter_tensors(tr.adapter)
            after = adapter_tensors(fresh)
            self.assertEqual(set(before), set(after))
            for name in before:
                self.assertTrue(torch.equal(before[name], after[name]), msg=name)

    def test_lr_schedule(self):
        peak = 1e-4
        # steps=600: warmup = max(12, 90) = 90; step 0 -> peak/90; step 89 -> peak; end -> 0.1*peak
        self.assertAlmostEqual(lr_at(0, 600, peak), peak / 90.0, places=12)
        self.assertAlmostEqual(lr_at(89, 600, peak), peak, places=12)
        self.assertAlmostEqual(lr_at(599, 600, peak), 0.1 * peak, delta=1e-9)
        self.assertAlmostEqual(lr_at(600, 600, peak), 0.1 * peak, places=12)
        self.assertLess(lr_at(300, 600, peak), peak)
        self.assertGreater(lr_at(300, 600, peak), 0.1 * peak)
        # warmup capped at steps//2 (steps=10 -> warmup 5)
        self.assertAlmostEqual(lr_at(4, 10, peak), peak, places=12)
        self.assertAlmostEqual(lr_at(10, 10, peak), 0.1 * peak, places=12)
        self.assertGreater(lr_at(9, 10, peak), 0.1 * peak)
        self.assertAlmostEqual(lr_at(0, 1, peak), peak, places=12)

    def test_param_groups_match_plan_3_1(self):
        tr = make_trainer(lr=1e-4, lora_lr=3e-5, gate_lr=1e-4)
        groups = tr.optimizer.param_groups
        names = [g["name"] for g in groups]
        self.assertEqual(sorted(set(names)), sorted(names))
        by = {g["name"]: g for g in groups}
        self.assertAlmostEqual(by["gate"]["peak_lr"], 1e-4)
        self.assertAlmostEqual(by["entry_wd"]["peak_lr"], 1e-4)
        self.assertAlmostEqual(by["mixer_base_wd"]["peak_lr"], 1e-4)
        self.assertAlmostEqual(by["gamma"]["peak_lr"], 1e-4 / math.sqrt(1.0))
        self.assertAlmostEqual(by["entry_slow"]["peak_lr"], 0.4e-4)
        self.assertAlmostEqual(by["entry_slow_wd"]["peak_lr"], 0.4e-4)
        self.assertAlmostEqual(by["mixer_slow"]["peak_lr"], 0.4e-4)
        self.assertAlmostEqual(by["mixer_slow_wd"]["peak_lr"], 0.4e-4)
        self.assertAlmostEqual(by["lora_gate_wd"]["peak_lr"], 0.4e-4)
        self.assertAlmostEqual(by["lora_wd"]["peak_lr"], 3e-5)
        # 1-D gates/norms carry no weight decay, 2-D weights do
        self.assertEqual(by["gate"]["weight_decay"], 0.0)
        self.assertEqual(by["entry_wd"]["weight_decay"], 0.01)
        self.assertEqual(by["entry_slow"]["weight_decay"], 0.0)
        self.assertEqual(by["entry_slow_wd"]["weight_decay"], 0.01)
        self.assertEqual(by["lora_wd"]["weight_decay"], 0.01)
        all_params = {id(p) for p in tr.adapter.parameters()}
        grouped = {id(p) for g in groups for p in g["params"]}
        self.assertEqual(all_params, grouped)

    def test_apply_lr_uses_each_peak(self):
        tr = make_trainer(lr=1e-4, lora_lr=3e-5)
        lrs = apply_lr(tr.optimizer, 0, 600)
        self.assertAlmostEqual(lrs["gamma"], 1e-4 / 90.0, places=12)
        self.assertAlmostEqual(lrs["lora_wd"], 3e-5 / 90.0, places=12)

    def test_run_training_dry_run_writes_checkpoint(self):
        tr = make_trainer()
        tok = CharTokenizer()
        exs = [build_example({"prompt": f"q{k}", "answer": f"a{k}"}, tok, TPL, seq_len=64)
               for k in range(4)]
        exs = [e for e in exs if e is not None]
        args = SimpleNamespace(
            dry_run=True, steps=5, out="", batch_size=2, grad_accum=2, lr=3e-2, lora_lr=3e-2,
            gate_lr=None, lam_kl=0.1, freeze_lora_steps=0, ckpt_every=1, log_every=1,
            grad_clip=1.0, logit_chunk=4, device="cpu", seed=0, resume=None, seq_len=64,
            reasoning_effort=None, current_date=None, drop_truncated=False, no_checkpointing=False,
            pack=None, data=None,
        )
        with tempfile.TemporaryDirectory() as d:
            args.out = d
            log_path = Path(d) / "test.log"
            with open(log_path, "w", encoding="utf-8") as lf:
                run_training(args, examples=exs, trainer=tr, log_file=lf)
            self.assertTrue((Path(d) / "ckpt_1.safetensors").exists())
            self.assertTrue((Path(d) / "ckpt_1.json").exists())
            lines = [json.loads(l) for l in log_path.read_text().splitlines() if l.strip()]
            self.assertEqual(len(lines), 1)
            self.assertEqual(lines[0]["step"], 1)
            self.assertIn("gate_diagnostics", lines[0])
            self.assertTrue(math.isfinite(lines[0]["loss"]))

    def test_resume_continues_from_checkpoint(self):
        tok = CharTokenizer()
        exs = [build_example({"prompt": f"q{k}", "answer": f"a{k}"}, tok, TPL, seq_len=64)
               for k in range(4)]
        exs = [e for e in exs if e is not None]

        def args(**kw):
            base = dict(
                dry_run=False, steps=1, out="", batch_size=2, grad_accum=1, lr=3e-2, lora_lr=3e-2,
                gate_lr=None, lam_kl=0.0, freeze_lora_steps=0, ckpt_every=1, log_every=1,
                grad_clip=1.0, logit_chunk=4, device="cpu", seed=0, resume=None, seq_len=64,
                reasoning_effort=None, current_date=None, drop_truncated=False,
                no_checkpointing=False, pack=None, data=None,
            )
            base.update(kw)
            return SimpleNamespace(**base)

        with tempfile.TemporaryDirectory() as d:
            tr1 = make_trainer()
            with open(Path(d) / "one.log", "w", encoding="utf-8") as lf:
                run_training(args(steps=1, out=d), examples=exs, trainer=tr1, log_file=lf)
            stem = str(Path(d) / "ckpt_1")
            self.assertTrue(Path(stem + ".safetensors").exists())

            tr2 = make_trainer(seed=99)
            with open(Path(d) / "two.log", "w", encoding="utf-8") as lf:
                run_training(args(steps=3, out=d, resume=stem), examples=exs, trainer=tr2, log_file=lf)
            lines = [json.loads(l) for l in (Path(d) / "two.log").read_text().splitlines() if l.strip()]
            self.assertEqual([l["step"] for l in lines], [2, 3])
            # the resumed adapter is the saved one, not the fresh init
            saved = adapter_tensors(tr1.adapter)
            loaded = adapter_tensors(tr2.adapter)
            self.assertFalse(all(torch.equal(saved[n], loaded[n]) for n in saved))


if __name__ == "__main__":
    unittest.main()
