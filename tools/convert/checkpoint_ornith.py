"""A whole Ornith-1.5 pack (qwen35moe) from its NVFP4 checkpoint, for tools/convert/convert.py. The pack is
checkpoint_qwen35moe.py's; the checkpoint differs from the one that reader takes:

  - the layers' routed experts are stored one by one and already in NVFP4 (`mlp.experts.{e}.{gate,up,down}_proj.weight`,
    with `weight_scale` and `weight_scale_2`): their codes and scales are kept, laid out in the pack's 64-value blocks
    with each matrix's tensor scale in the blob's tail. The next-token block's are BF16 and are rounded as that reader
    rounds them
  - the GDN value heads come from the config (32 for the 35B-A3B, 64 for the 122B)
  - the model card's title names the pack: the card has no base_model

Needs numpy.
"""
from __future__ import annotations

import json
import pathlib
import re

import checkpoint as C
import checkpoint_qwen35 as Q
import checkpoint_qwen35moe as M
import model_sections as S

ROLES = ("gate_proj", "up_proj", "down_proj")
PER_EXPERT = re.compile(r"model\.(?:language_model\.)?layers\.\d+\.mlp\.experts\.0\.gate_proj\.weight_scale$")


def stores_experts_one_by_one(d: pathlib.Path) -> bool:
    """Whether a qwen3_5_moe checkpoint's own layers hold quantized experts one by one. The next-token block's names
    (`mtp.layers.N`) do not count: a checkpoint with fused experts may store that block's one by one."""
    idx = d / "model.safetensors.index.json"
    if not idx.is_file():
        return False
    return any(PER_EXPERT.match(k) for k in json.loads(idx.read_text(encoding="utf-8"))["weight_map"])


def _stored_expert_job(args):
    """Blobs of a run of NVFP4 experts as stored, each padded to the pack's stride."""
    entries, n, pad = args
    b = C._expert_job((entries, n))
    if isinstance(b, str):
        return b
    size = len(b) // n
    return b"".join(b[i * size:(i + 1) * size] + bytes(pad) for i in range(n))


class OrnithPlan(M.MoePlan):
    V_HEADS = None

    def _layer_experts(self, ck, prefix):
        if prefix == M.MTP_PREFIX:
            return super()._layer_experts(ck, prefix)
        shapes = (self.ff, self.hidden), (self.ff, self.hidden), (self.hidden, self.ff)
        experts = []
        for e in range(self.n_expert):
            mats = []
            for role, (rows, cols) in zip(ROLES, shapes):
                base = f"{prefix}mlp.experts.{e}.{role}."
                ck.need(base + "weight", "U8", (rows, cols // 2))
                ck.need(base + "weight_scale", "F8_E4M3", (rows, cols // 16))
                ck.need(base + "weight_scale_2", "F32", ())
                w, sc, t = (ck.t[base + k] for k in ("weight", "weight_scale", "weight_scale_2"))
                mats.append(((w[0], w[1], w[3]), (sc[0], sc[1], sc[3]), (t[0], t[1])))
            experts.append(mats)
        return experts

    def default_name(self) -> str:
        readme = self.ck.dir / "README.md"
        for line in readme.read_text(encoding="utf-8").splitlines() if readme.is_file() else []:
            m = re.fullmatch(r"#\s+(Ornith-1\.5-[\w.-]+)\s*", line)
            if m:
                return m.group(1)
        raise S.ConvertError("README.md has no '# Ornith-1.5-...' title to name the pack by: pass --name")

    def _chunks(self, pool, layers):
        if layers[0] >= self.n_layers:      # the next-token block's
            yield from super()._chunks(pool, layers)
            return

        def jobs():
            for l in layers:
                for e in range(0, self.n_expert, M.EXPERTS_PER_JOB):
                    run = self.experts[l][e:e + M.EXPERTS_PER_JOB]
                    yield (run, len(run), self.pad)
        for b in S.bounded_imap(pool, _stored_expert_job, jobs(), 4 * 24):
            if isinstance(b, str):
                raise S.ConvertError(b)
            yield b

    def write_sections(self, job, w, pool):
        meta = super().write_sections(job, w, pool)
        meta["experts"]["source"] = ("the checkpoint's per-expert NVFP4 tensors, as stored; the next-token block's BF16 "
                                     "experts rounded once on the GPU")
        return meta


def build(a, Job, fingerprint, die) -> None:
    Q.build(a, Job, fingerprint, die, OrnithPlan)
