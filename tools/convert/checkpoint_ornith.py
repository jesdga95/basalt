"""A whole Ornith-1.5 pack (Qwen3.5-family hybrid: GDN and gated attention layers, a routed-expert SwiGLU FFN with a
gated shared expert) from NVIDIA Model Optimizer's NVFP4 checkpoint, for tools/convert/convert.py.

Ornith-1.5 is the qwen35moe architecture with two geometry differences from the Qwen3.6-35B-A3B pack
(docs/models/qwen36-35b-a3b.md):

  - 64 GDN value heads over 16 key heads (the 35B-A3B has 32 over 16), so the value-head permutation's ratio is 4
    and not 3, and
  - 32 query heads over 2 KV heads, a group of 16 (the 35B-A3B has 16 over 2, a group of 8).

Everything else is the family's: 256 routed experts per layer, top-8, one shared expert with its scalar sigmoid
gate, one next-token block, interleaved M-RoPE, and zero-centred RMSNorm.

The checkpoint differs from the 35B-A3B's in one more way: its routed experts are NOT fused.  Model Optimizer
wrote them per expert, as `model.language_model.layers.N.mlp.experts.E.{gate,up,down}_proj.weight` with the codes
as stored (E2M1 pairs), a `weight_scale` (UE4M3 per 16 values) beside them and a `weight_scale_2` (FP32) the
tensor scale.  The next-token block's experts are per expert too, but BF16.  So:

  experts / experts.layout  each routed expert's NVFP4 rows moved into Basalt's 64-value blocks (the codes and the
                        scales unchanged, the nibbles repacked) and the FP32 tail {s_gate, s_up, s_down, 0} from
                        each matrix's weight_scale_2
  mtp/experts / mtp/experts.layout   the next-token block's experts, per expert, BF16 rounded once to NVFP4 on the
                        GPU (the 27B pack's rounding) and laid out as the body's
  gguf           the layer tensors, the router and the shared expert: the projections the checkpoint quantized
                        kept as stored (F8_E4M3, and the shared expert's NVFP4 as NVFP4 planes), the next-token
                        block's BF16 projections as Q8_0, the routers BF16, the norms F32, the embeddings BF16, the
                        head NVFP4 planes as stored

Needs numpy, and the GPU rounding (fp4q_cuda) for the next-token block's experts.
"""
from __future__ import annotations

import re

import numpy as np

import checkpoint as C
import checkpoint_qwen35 as Q
import fp4q_cuda
import model_sections as S

ARCH = "qwen35moe"
EXPERTS_PER_JOB = 4
BLOB_ALIGN = 144   # lcm(36, 16): MMQ strides experts in whole 36-byte blocks, and reads them 16-byte aligned
LAYER_PREFIX = "model.language_model.layers."
MTP_PREFIX = "mtp.layers.0."
ROLES = ("gate_proj", "up_proj", "down_proj")

# the dense plan's rules without its FFN, plus the MoE FFN's tensors (the routed experts are not a plan tensor)
MOE_RULES = {k: v for k, v in Q.LAYER.items() if not k.startswith("mlp.")}
MOE_RULES.update({
    "mlp.gate.weight": ("ffn_gate_inp.weight", "BF16", "id"),
    "mlp.shared_expert.gate_proj.weight": ("ffn_gate_shexp.weight", "Q8", "id"),
    "mlp.shared_expert.up_proj.weight": ("ffn_up_shexp.weight", "Q8", "id"),
    "mlp.shared_expert.down_proj.weight": ("ffn_down_shexp.weight", "Q8", "id"),
    "mlp.shared_expert_gate.weight": ("ffn_gate_inp_shexp.weight", "BF16", "id"),
})


def _body_expert_job(args):
    """The body's experts, NVFP4 as stored: each blob [gate | up | down] and the FP32 scale tail, padded.

    checkpoint.py's expert job writes the blob unpadded; MMQ strides experts in whole 144-byte blocks, so each
    expert's blob is padded to that multiple (the layout's blob_bytes).
    """
    entries, n, pad = args[0], args[1], args[2]
    b = C._expert_job((entries, n))
    if isinstance(b, str):
        return b
    per = len(b) // n
    return b"".join(b[i * per:(i + 1) * per] + bytes(pad) for i in range(n))


def _mtp_expert_job(args):
    """The next-token block's experts, BF16 -> NVFP4 on the GPU: blobs [gate | up | down] and the FP32 scale tail.

    The same rounding as the 27B pack (the NVFP4 checkpoint's own): per matrix the tensor scale amax / (6 x 448),
    per 16 values the UE4M3 scale of least squared error near amax / 6.
    """
    entries, n, pad = args[0], args[1], args[2]
    out = []
    for e in range(n):
        tail = []
        for path, off, r, c in entries[e]:
            u = np.fromfile(path, dtype="<u2", count=r * c, offset=off)
            x = S._bf16_to_f32(u).reshape(r, c)
            if not np.isfinite(x).all():
                return f"expert {e}: a non-finite value"
            gs = Q.fp4q_global(float(np.abs(x).max()))
            done = fp4q_cuda.rows_bf16(u, r, c, gs)
            codes, sc = done if done is not None else Q.fp4q_rows(x, gs)
            out.append(C.nvfp4_rows(codes, sc).tobytes())
            tail.append(gs)
        out.append(np.array(tail + [0.0], dtype="<f4").tobytes())
        out.append(bytes(pad))
    return b"".join(out)


class OrnithPlan(Q.Plan):
    ARCH = ARCH
    TEXT_TYPE = "qwen3_5_moe_text"
    RULES = MOE_RULES
    V_HEADS = None                   # the GDN value heads come from the config (32 for the 35B, 64 for the 122B)
    DENSE = False

    def keys(self, ck):
        """Every language-model tensor but the routed experts, the next-token block's (in its own file) after the layers."""
        mtp = [k for k in ck.t if k.startswith("mtp.")]
        return [k for k in [k for k in ck.order if not k.startswith("mtp.")] + mtp
                if not k.rpartition(".mlp.")[2].startswith("experts")]

    def __init__(self, ck, head=None):
        tc = ck.text
        self.experts = {}      # layer id (block_count for the next-token block) -> the per-expert tensors
        self.n_expert, self.ff, self.hidden = int(tc["num_experts"]), int(tc["moe_intermediate_size"]), int(tc["hidden_size"])
        if int(tc["num_experts_per_tok"]) > self.n_expert or int(tc.get("shared_expert_intermediate_size", 0)) != self.ff:
            raise S.ConvertError("config.json: the routed and shared experts differ in width, which the pack does not hold")
        n_layers = int(tc["num_hidden_layers"])
        self.n_layers = n_layers
        h, ff = self.hidden, self.ff
        # the body's experts: NVFP4, per expert
        for l in range(n_layers):
            prefix = f"{LAYER_PREFIX}{l}.mlp.experts."
            self.experts[l] = self._nvfp4_entries(ck, prefix, n_layers)
        # the next-token block's experts: BF16, per expert
        if int(tc.get("mtp_num_hidden_layers", 0)) == 1:
            self.experts[n_layers] = self._bf16_entries(ck, MTP_PREFIX + "mlp.experts.", n_layers)
        super().__init__(ck, head)
        if self.ff % 64 or self.hidden % 64:
            raise S.ConvertError("NVFP4 expert rows must be whole 64-value blocks")
        mats = (self.ff, self.hidden), (self.ff, self.hidden), (self.hidden, self.ff)
        raw = sum(r * S.nvfp4_row_bytes(c) for r, c in mats) + S.NVFP4_TAIL
        self.blob = -(-raw // BLOB_ALIGN) * BLOB_ALIGN
        self.pad = self.blob - raw

    def default_name(self) -> str:
        """The pack's name without --name: the model card's title ("# Ornith-1.5-35B-A3B"), the name the engine reports
        for the model.  The card has no base_model to fall back on, so a checkpoint without the title needs --name."""
        readme = self.ck.dir / "README.md"
        for line in readme.read_text(encoding="utf-8").splitlines() if readme.is_file() else []:
            m = re.fullmatch(r"#\s+(Ornith-1\.5-[\w.-]+)\s*", line)
            if m:
                return m.group(1)
        raise S.ConvertError("README.md has no '# Ornith-1.5-...' title to name the pack by: pass --name")

    def _nvfp4_entries(self, ck, prefix, n_layers):
        """One layer's experts, per expert: each role's (codes, scales, tensor scale) as checkpoint.py's reader has them."""
        h, ff = self.hidden, self.ff
        shapes = {"gate_proj": (ff, h), "up_proj": (ff, h), "down_proj": (h, ff)}
        entries = []
        for e in range(self.n_expert):
            ex = []
            for r in ROLES:
                rows, cols = shapes[r]
                base = f"{prefix}{e}.{r}."
                ck.need(base + "weight", "U8", (rows, cols // 2))
                ck.need(base + "weight_scale", "F8_E4M3", (rows, cols // 16))
                ck.need(base + "weight_scale_2", "F32", ())
                w = ck.t[base + "weight"]
                sc = ck.t[base + "weight_scale"]
                t = ck.t[base + "weight_scale_2"]
                ex.append(((w[0], w[1], w[3]), (sc[0], sc[1], sc[3]), (t[0], t[1])))
            entries.append(ex)
        return entries

    def _bf16_entries(self, ck, prefix, n_layers):
        """One layer's experts, per expert, BF16: each role's (path, offset, rows, cols)."""
        h, ff = self.hidden, self.ff
        shapes = {"gate_proj": (ff, h), "up_proj": (ff, h), "down_proj": (h, ff)}
        entries = []
        for e in range(self.n_expert):
            ex = []
            for r in ROLES:
                rows, cols = shapes[r]
                name = f"{prefix}{e}.{r}.weight"
                ck.need(name, "BF16", (rows, cols))
                p, off, _, _, _ = ck.t[name]
                ex.append((str(p), off, rows, cols))
            entries.append(ex)
        return entries

    def make_kv(self, name):
        tc = self.ck.text
        kv = Q.model_kv(self.ck, name, ARCH)
        A = ARCH + "."
        kv.pop(A + "feed_forward_length", None)
        kv.update({
            A + "expert_count": self.n_expert,
            A + "expert_used_count": int(tc["num_experts_per_tok"]),
            A + "expert_feed_forward_length": self.ff,
            A + "expert_shared_feed_forward_length": int(tc["shared_expert_intermediate_size"]),
        })
        return kv

    def _chunks(self, pool, layers):
        """The `experts` (NVFP4, as stored) or `mtp/experts` (BF16, rounded on the GPU) blobs of these layers.

        The two sections differ in the checkpoint's form, so in the job they get, but both lay their blobs out
        the same way: [gate | up | down] and the FP32 scale tail, padded to the 144-byte multiple MMQ strides
        experts in.
        """
        mtp = bool(layers) and layers[0] >= self.n_layers

        def jobs():
            for l in layers:
                entries = self.experts[l]
                for e in range(0, self.n_expert, EXPERTS_PER_JOB):
                    n = min(EXPERTS_PER_JOB, self.n_expert - e)
                    yield (entries[e:e + n], n, self.pad)

        job = _mtp_expert_job if mtp else _body_expert_job
        for b in S.bounded_imap(pool, job, jobs(), 4 * 24):
            if isinstance(b, str):
                raise S.ConvertError(b)
            yield b

    def _layout(self, layers):
        total = len(layers) * self.n_expert * self.blob
        rows = [(l, S.NVFP4, S.NVFP4, i * self.n_expert * self.blob, self.blob) for i, l in enumerate(layers)]
        return total, S.nvfp4_layout_text(self.n_expert, total, rows)

    def write_sections(self, job, w, pool):
        main, mtp = list(range(self.n_layers)), [l for l in self.experts if l >= self.n_layers]
        for name, layers in (("experts", main), ("mtp/experts", mtp)):
            if not layers:
                continue
            total, layout = self._layout(layers)
            job.chunks(name, self._chunks(pool, layers), total)
            if w.entries[-1][2] != total:
                raise S.ConvertError(f"{name}: {w.entries[-1][2]} bytes written, {total} planned")
            job.bytes(name + ".layout", layout)
        return {"experts": {
            "format": "nvfp4", "count": self.n_expert, "used": int(self.ck.text["num_experts_per_tok"]), "ff": self.ff,
            "blob_bytes": self.blob, "layers": len(main), "mtp_layers": len(mtp),
            "source": "the checkpoint's per-expert NVFP4 tensors, as stored; the next-token block's BF16 experts rounded "
                      "once on the GPU"}}


def build(a, Job, fingerprint, die) -> None:
    Q.build(a, Job, fingerprint, die, OrnithPlan)
