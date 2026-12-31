"""Experimental text-only conversion of MiniCPM-o 5.5 BF16 safetensors."""
from copy import copy

import checkpoint_qwen35 as Q
import checkpoint_qwen35moe as M
import model_sections as S

MEDIA = ("vpm.", "resampler.", "apm.", "audio_projection_layer.", "tts.")
BLOCK = ["linear_attention"] * 3 + ["full_attention"]


def text_names(layer_types):
    """The full set of expected text tensors, including fused experts."""
    names = {"llm.model.embed_tokens.weight": "model.language_model.embed_tokens.weight",
             "llm.model.norm.weight": "model.language_model.norm.weight", "llm.lm_head.weight": "lm_head.weight"}
    for i, kind in enumerate(layer_types):
        other = "self_attn." if kind == "linear_attention" else "linear_attn."
        for k in (*M.MOE_RULES, *M.EXPERT_KEYS):
            if not k.startswith(other):
                names[f"llm.model.layers.{i}.{k}"] = f"{M.LAYER_PREFIX}{i}.{k}"
    return names


def text_checkpoint(src):
    """Make a view of the original shards. Keep physical offsets and the unmodified source config."""
    cfg = src.config
    if (cfg.get("model_type"), cfg.get("version"), cfg.get("text_model_type")) != ("minicpmo", "5.5", M.MoePlan.TEXT_TYPE):
        raise S.ConvertError("expected MiniCPM-o 5.5 with a Qwen3.5 MoE text model")
    n = cfg.get("num_hidden_layers")
    kinds = cfg.get("layer_types")
    if (not isinstance(kinds, list) or not kinds or n != len(kinds) or kinds != BLOCK * (len(kinds) // 4)
            or cfg.get("full_attention_interval", 4) != 4):
        raise S.ConvertError("MiniCPM-o 5.5 requires three linear attention layers followed by one full attention layer")
    if cfg.get("quantization_config") or cfg.get("mtp_num_hidden_layers", 0) not in (0, 1):
        raise S.ConvertError("expected the unquantized MiniCPM-o 5.5 checkpoint")

    # The release declares one MTP layer but ships no MTP tensors. Reject any actual
    # drafter or unknown tensors instead of silently dropping them with the media towers.
    ck = copy(src)
    ck.text = dict(cfg, model_type=M.MoePlan.TEXT_TYPE, full_attention_interval=4, mtp_num_hidden_layers=0)
    names = text_names(kinds)
    ck.t = {}
    for key, entry in src.t.items():
        if key.startswith(MEDIA):
            continue
        if key not in names:
            raise S.ConvertError(f"unexpected MiniCPM-o tensor: {key}")
        if entry[2] != "BF16":
            raise S.ConvertError(f"{key}: expected BF16, found {entry[2]}")
        ck.t[names[key]] = entry
    missing = names.keys() - src.t.keys()
    if missing:
        raise S.ConvertError(f"missing MiniCPM-o tensor: {min(missing)}")
    ck.order = list(ck.t)
    for key in ("model.language_model.embed_tokens.weight", "lm_head.weight"):
        ck.need(key, "BF16", (cfg["vocab_size"], cfg["hidden_size"]))
    ck.need("model.language_model.norm.weight", "BF16", (cfg["hidden_size"],))
    for i in range(n):
        prefix = f"{M.LAYER_PREFIX}{i}.mlp."
        ck.need(prefix + "gate.weight", "BF16", (cfg["num_experts"], cfg["hidden_size"]))
        ck.need(prefix + "shared_expert_gate.weight", "BF16", (1, cfg["hidden_size"]))
    return ck


class MiniCPMOPlan(M.MoePlan):
    TEXT_ONLY = True

    def __init__(self, ck, head=None):
        super().__init__(text_checkpoint(ck), head)

    def make_kv(self, name):
        kv = super().make_kv(name)
        if not kv.get("tokenizer.chat_template", "").strip():
            raise S.ConvertError("MiniCPM-o 5.5 needs its chat_template.jinja")
        for token, role in (("bos", "bos"), ("eos", "eos"), ("pad", "padding")):
            key = token + "_token_id"
            expected = self.ck.text.get(key)
            if expected is None or expected != kv.get(f"tokenizer.ggml.{role}_token_id"):
                raise S.ConvertError(f"MiniCPM-o 5.5: tokenizer and config.json disagree on {key}")
        return kv


def build(ap, a, Job, fingerprint, die):
    if not a.no_vision:
        ap.error("MiniCPM-o 5.5 requires --no-vision for text only (vision, audio and speech are omitted)")
    allowed = {"trunk_bf16", "checkpoint", "no_vision", "out", "name", "workers", "force", "max_part_gb"}
    for key, value in vars(a).items():
        if key not in allowed and value != ap.get_default(key):
            ap.error(f"MiniCPM-o 5.5 does not support --{key.replace('_', '-')}")
    if not a.out or a.workers < 1:
        ap.error("MiniCPM-o 5.5 requires --out and a positive worker count")
    a.name = a.name or "MiniCPM-o 5.5 text NVFP4"
    Q.build(a, Job, fingerprint, die, MiniCPMOPlan)
