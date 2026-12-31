"""A qwen35moe pack from a MiniCPM-O 5.5 checkpoint (minicpmo, `text_model_type` qwen3_5_moe_text), for
tools/convert/convert.py: the text model's 40 hybrid GDN / gated-attention layers and its 256 routed experts,
as the Qwen3.5-MoE pack the engine reads. The checkpoint wraps the text model in `llm.*` and carries a vision
tower, an audio encoder, a resampler and a TTS model beside it; the pack is text-only.

  gguf / experts / experts.layout   the language model, as checkpoint_qwen35moe.MoePlan builds it: `llm.model.*`
                                     names are normalized onto the `model.language_model.*` / `lm_head.weight`
                                     names the plan reads, and the fused experts are rounded once to NVFP4
  no vision/mmproj, no vision/text_vocab: the pack is text-only, so the build writes neither

The GDN geometry is the one the qwen35moe plan was built for (linear_num_key_heads 16, linear_num_value_heads 32,
head dims 128), so S.GDN_K_HEADS / GDN_HEAD / MoePlan.V_HEADS are unchanged. The config claims an MTP block
(`mtp_num_hidden_layers` 1) but the checkpoint holds no `mtp.*` tensor, so the plan never hunts for one and the
pack claims none (`nextn_predict_layers` 0).

Needs numpy.
"""
from __future__ import annotations

import checkpoint as C
import checkpoint_qwen35 as Q
import checkpoint_qwen35moe as M
import model_sections as S

ARCH = "qwen35moe"

# The pre-tokenizer split as the MiniCPM-O checkpoint's tokenizer.json writes it (Qwen3.5's, minus the \p{M}
# classes). Accepting this one lets C.tokenizer_kv read the checkpoint's own tokenizer definition; the pack's
# tokenizer metadata still comes out as the engine's canonical QWEN35 pattern via extract_metadata.
MINICP_MO_SPLIT = ("(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}|"
                   " ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+")


def _remap(k: str) -> str | None:
    """`llm.*` language-model names onto the `model.language_model.*` / `lm_head.weight` names the qwen35moe plan
    reads; the vision, audio, resampler and TTS towers dropped."""
    if k.startswith("llm.model.layers."):
        return "model.language_model.layers." + k[len("llm.model.layers."):]
    if k == "llm.model.embed_tokens.weight":
        return "model.language_model.embed_tokens.weight"
    if k == "llm.model.norm.weight":
        return "model.language_model.norm.weight"
    if k == "llm.lm_head.weight":
        return "lm_head.weight"
    if k.startswith(("vpm.", "apm.", "tts.", "resampler.", "audio_projection_layer.", "token2wav")):
        return None
    return k


class MinicpmoPlan(M.MoePlan):
    """The qwen35moe plan for a MiniCPM-O checkpoint: the language-model tensors, remapped, and nothing else."""

    TEXT_TYPES = ("minicpmo", "qwen3_5_moe_text")
    MTP_EXPERTS = False            # the config claims an MTP block the checkpoint does not hold
    ALLOW_MTP = False              # no mtp.* tensors exist to check for
    TEXT_ONLY = True               # no vision tower, no mmproj / text_vocab sections
    CKPT_REMAP = _remap

    def make_kv(self, name):
        """The qwen35moe pack's metadata, from the checkpoint's own tokenizer definition, claiming no MTP block."""
        kv = Q.model_kv(self.ck, name, ARCH, split=MINICP_MO_SPLIT)
        A = ARCH + "."
        kv.pop(A + "feed_forward_length", None)
        kv[A + "nextn_predict_layers"] = 0
        # config carries no full_attention_interval; derive from layer_types
        # (first full-attention layer at index 3 -> interval 4, as Qwen3.6 packs)
        kv[A + "full_attention_interval"] = 4
        kv.update({
            A + "expert_count": self.n_expert,
            A + "expert_used_count": int(self.ck.text["num_experts_per_tok"]),
            A + "expert_feed_forward_length": self.ff,
            A + "expert_shared_feed_forward_length": int(self.ck.text["shared_expert_intermediate_size"]),
        })
        return kv


def build(a, Job, fingerprint, die) -> None:
    Q.build(a, Job, fingerprint, die, MinicpmoPlan)
