"""Nemotron-H (GGUF architectures `nemotron_h_moe` and `nemotron_h`): NVIDIA's hybrid of Mamba-2, attention and (latent)
mixture-of-experts layers - Nemotron 3 Nano and Super, the text model of Nemotron 3.5 Super VL, and the dense Nemotron-H.

Every tensor keeps the GGUF's type: the float tensors in `dense`, the quantized non-expert tensors in `gguf`, the routed
experts of the MoE layers in `experts`, listed by layer id. A routed expert is not gated: its blob is [up | down] (the
engine's nemotronh adapter reads it so), with up in the latent width when the model has `moe_latent_size`. There is no
drafter in a GGUF (llama.cpp's converter leaves the MTP layers out) and no vision tower.

A layer's kind follows from the metadata as llama.cpp writes it: attention when `attention.head_count_kv` gives it heads,
MoE when `feed_forward_length` gives it a width and it has a router, a dense MLP when it gives a width and no router,
Mamba-2 otherwise. `meta.geometry.layer_kinds` records them in the release's own notation (M, E, *, -).
"""
from __future__ import annotations

from . import Arch, gguf_stem, register

P_MOE, P_DENSE = "nemotron_h_moe.", "nemotron_h."

MAMBA_TENSORS = ("ssm_in.weight", "ssm_conv1d.weight", "ssm_conv1d.bias", "ssm_dt.bias", "ssm_a", "ssm_d", "ssm_norm.weight",
                 "ssm_out.weight")
ATTN_TENSORS = ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight")
MOE_TENSORS = ("ffn_gate_inp.weight", "exp_probs_b.bias", "ffn_up_exps.weight", "ffn_down_exps.weight")
SHEXP_TENSORS = ("ffn_up_shexp.weight", "ffn_down_shexp.weight")
LATENT_TENSORS = ("ffn_latent_down.weight", "ffn_latent_up.weight")
MLP_TENSORS = ("ffn_up.weight", "ffn_down.weight")


def _prefix(kv: dict) -> str:
    return P_MOE if kv.get("general.architecture") == "nemotron_h_moe" else P_DENSE


def _per_layer(kv: dict, key: str, n: int) -> list[int]:
    v = kv.get(key)
    if isinstance(v, list):
        return [int(x) for x in v]
    return [int(v or 0)] * n


def layer_kinds(kv: dict, names) -> str:
    """The release's notation, one letter a layer: M Mamba-2, * attention, E MoE, - dense MLP."""
    p = _prefix(kv)
    n = int(kv[p + "block_count"])
    heads = _per_layer(kv, p + "attention.head_count_kv", n)
    ff = _per_layer(kv, p + "feed_forward_length", n)
    out = []
    for l in range(n):
        if heads[l] > 0:
            out.append("*")
        elif ff[l] > 0:
            out.append("E" if f"blk.{l}.ffn_gate_inp.weight" in names else "-")
        else:
            out.append("M")
    return "".join(out)


class NemotronH(Arch):
    name = "nemotronh"
    side_sections = False     # no hc8, no --mtp-source; vision is not ported
    sampling_kv = {}          # the GGUF carries general.sampling.temp and general.sampling.top_p
    expert_roles = ("up", "down")

    def expert_layers(self, model):
        return sorted(int(n.split(".")[1]) for n in model.where if n.endswith(".ffn_up_exps.weight"))

    def license(self, kv):
        name = kv.get("general.license.name") or kv.get("general.license") or "see the model card"
        lic = {"name": "NVIDIA Nemotron Open Model License" if name == "nvidia-nemotron-open-model-license" else name}
        if kv.get("general.license.link"):
            lic["url"] = kv["general.license.link"]
        if kv.get("general.quantized_by"):
            lic["quantized_by"] = kv["general.quantized_by"]
        return lic

    def default_name(self, first_gguf, kv, sections_from=False):
        return gguf_stem(first_gguf)

    def check(self, kv, own):
        from model_sections import ConvertError
        p = _prefix(kv)
        n = int(kv.get(p + "block_count", 0))
        if n <= 0:
            raise ConvertError(f"the GGUF has no {p}block_count")
        for key in ("ssm.conv_kernel", "ssm.state_size", "ssm.group_count", "ssm.inner_size", "ssm.time_step_rank"):
            if int(kv.get(p + key, 0)) <= 0:
                raise ConvertError(f"the GGUF lacks {p}{key} (the Mamba-2 geometry)")
        for key in ("attention.head_count_kv", "feed_forward_length"):
            v = kv.get(p + key)
            if isinstance(v, list) and len(v) != n:
                raise ConvertError(f"{p}{key} lists {len(v)} layers, the model has {n}")
        if p == P_MOE:
            if int(kv.get(p + "expert_used_count", 0)) > int(kv.get(p + "expert_count", 0)):
                raise ConvertError(f"the router keeps {kv.get(p + 'expert_used_count')} of {kv.get(p + 'expert_count')} experts")

    def meta_extra(self, kv, tensors, own):
        from model_sections import ConvertError
        p = _prefix(kv)
        names = set(tensors)
        kinds = layer_kinds(kv, names)
        latent = int(kv.get(p + "moe_latent_size", 0) or 0)
        shared = int(kv.get(p + "expert_shared_count", 0) or 0)
        m = lambda l, s: f"blk.{l}.{s}"
        for l, k in enumerate(kinds):
            need = ["attn_norm.weight"]
            if k == "M":
                need += MAMBA_TENSORS
            elif k == "*":
                need += ATTN_TENSORS
            elif k == "-":
                need += MLP_TENSORS
            else:
                need += [t for t in MOE_TENSORS if t not in ("ffn_up_exps.weight", "ffn_down_exps.weight")]
                if shared:
                    need += SHEXP_TENSORS
                if latent:
                    need += LATENT_TENSORS
            for s in need:
                if m(l, s) not in names:
                    raise ConvertError(f"layer {l} ({k}) has no {m(l, s)}")
        geometry = {k[len(p):]: v for k, v in kv.items() if k.startswith(p)}
        geometry["layer_kinds"] = kinds
        return {"arch": self.name, "geometry": geometry}


register(NemotronH(), "nemotron_h_moe", "nemotron_h")
