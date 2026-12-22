"""Gemma 4 tokenizer and model metadata for the GGUF section."""
from __future__ import annotations

import json
import math
import re

import checkpoint as C
import checkpoint_qwen35 as Q
import model_sections as S
import numpy as np
from checkpoint_gemma4_config import kv_sources, normalize_text_config as _normalize_text_config

ARCH = "gemma4"
BYTE = 6                      # llama.cpp's token type of a byte-fallback token


# ------------------------------------------------------------------ tokenizer
def _byte_spelling():
    """GPT-2's byte alphabet: a printable byte stands for itself, the others for U+0100 upward in byte order."""
    out, nxt = {}, 256
    for b in range(256):
        plain = 33 <= b <= 126 or 161 <= b <= 172 or 174 <= b <= 255
        out[b] = chr(b) if plain else chr(nxt)
        if not plain:
            nxt += 1
    return out


def tokenizer_kv(ck: C.Checkpoint) -> dict:
    """The checkpoint's SentencePiece-style BPE (normalizer: space -> U+2581, byte fallback) as the engine's BPE tables:
    a token's bytes are its text with U+2581 as a space, spelled in GPT-2's byte alphabet; a byte-fallback token keeps
    its `<0xNN>` text and type 6 (the engine reads it as that byte). The engine starts a piece from its characters (a byte-fallback token
    for a character the vocabulary lacks) and merges by rank, as the checkpoint's tokenizer does."""
    d = ck.dir
    tj = json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))
    tcfg = json.loads((d / "tokenizer_config.json").read_text(encoding="utf-8"))
    model = tj.get("model", {})
    if model.get("type") != "BPE" or not model.get("byte_fallback"):
        raise S.ConvertError("tokenizer.json: not a BPE model with byte fallback")
    norm = tj.get("normalizer") or {}
    if norm.get("type") != "Replace" or norm.get("pattern", {}).get("String") != " " or norm.get("content") != "▁":
        raise S.ConvertError("tokenizer.json: the normalizer is not the space -> U+2581 replace")
    pre = tj.get("pre_tokenizer") or {}
    if pre and not (pre.get("type") == "Split" and pre.get("pattern", {}).get("String") == " "):
        raise S.ConvertError("tokenizer.json: a pre-tokenizer other than the split on spaces (a no-op after the normalizer)")
    n_vocab = int(ck.text["vocab_size"])
    spell = _byte_spelling()
    vocab = model["vocab"]
    rev = {int(i): t for t, i in vocab.items()}
    added = {int(a["id"]): a for a in tj.get("added_tokens", [])}
    if max(rev) >= n_vocab:
        raise S.ConvertError(f"tokenizer.json: id {max(rev)} is beyond the vocabulary of {n_vocab}")
    tokens, types, raw_of = [], [], {}
    seen = {}
    for i in range(n_vocab):
        if i in added:
            tokens.append(added[i]["content"])
            types.append(C.CONTROL if added[i].get("special") else C.USER_DEFINED)
            continue
        if i not in rev:
            tokens.append(f"[PAD{i}]")
            types.append(C.UNUSED)
            continue
        t = rev[i]
        m = re.fullmatch(r"<0x([0-9A-F]{2})>", t)
        raw = bytes([int(m.group(1), 16)]) if m else t.replace("▁", " ").encode("utf-8")
        s = "".join(spell[b] for b in raw)
        if not m:
            if s in seen:
                raise S.ConvertError(f"tokenizer.json: tokens {seen[s]} and {i} have the same bytes")
            seen[s] = i
        raw_of[t] = s
        tokens.append(t if m else s)   # a byte-fallback token keeps its <0xNN> text (its byte spells a character's)
        types.append(BYTE if m else C.NORMAL)
    merges = []
    for mg in model["merges"]:
        a, b = mg if isinstance(mg, list) else mg.split(" ")
        if a not in raw_of or b not in raw_of or (a + b) not in raw_of:
            raise S.ConvertError(f"tokenizer.json: merge {a!r} {b!r} outside the vocabulary")
        merges.append(raw_of[a] + " " + raw_of[b])

    def token_id(key):
        v = tcfg.get(key)
        v = v.get("content") if isinstance(v, dict) else v
        return tokens.index(v) if v in tokens[:1024] else None

    kv = {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": ARCH, "tokenizer.ggml.tokens": tokens,
          "tokenizer.ggml.token_type": types, "tokenizer.ggml.merges": merges}
    for k, key in (("eos", "eos_token"), ("padding", "pad_token"), ("bos", "bos_token")):
        v = token_id(key)
        if v is not None:
            kv[f"tokenizer.ggml.{k}_token_id"] = int(v)
    kv["tokenizer.ggml.add_bos_token"] = False   # the chat template writes <bos>
    tpl = d / "chat_template.jinja"
    template = tpl.read_text(encoding="utf-8") if tpl.is_file() else tcfg.get("chat_template")
    if template:
        kv["tokenizer.chat_template"] = template
    return kv


# ------------------------------------------------------------------ metadata
def model_config_kv(ck: C.Checkpoint, drafter: C.Checkpoint | None, name: str | None) -> dict:
    c, tc = ck.config, _normalize_text_config(ck.text)
    A = ARCH + "."
    d = ck.dir
    gen = json.loads((d / "generation_config.json").read_text(encoding="utf-8")) if (d / "generation_config.json").is_file() else {}
    card = C.front_matter(d / "README.md")
    rope = tc["rope_parameters"]
    full_r, swa_r = rope["full_attention"], rope["sliding_attention"]
    if swa_r.get("rope_type") != "default" or full_r.get("rope_type") != "proportional":
        raise S.ConvertError("config.json: rope types other than default (sliding) and proportional (full)")
    if tc.get("final_logit_softcapping") is None:
        raise S.ConvertError("config.json: no final_logit_softcapping")
    kinds = tc["layer_types"]
    kv = {"general.architecture": ARCH, "general.type": "model"}
    if "top_k" in gen:
        kv["general.sampling.top_k"] = int(gen["top_k"])
    if "top_p" in gen:
        kv["general.sampling.top_p"] = C.f32(gen["top_p"])
    if "temperature" in gen:
        kv["general.sampling.temp"] = C.f32(gen["temperature"])
    if name:
        kv["general.name"] = name
    if "license" in card:
        kv["general.license"] = card["license"]
    h = int(tc["hidden_size"])
    kv.update({
        A + "block_count": int(tc["num_hidden_layers"]),
        A + "context_length": int(tc["max_position_embeddings"]),
        A + "embedding_length": h,
        # the embedding is scaled by sqrt(hidden) rounded to BF16, as the checkpoint's BF16 model multiplies it
        A + "embedding_scale": _bf16_value(math.sqrt(h)),
        A + "vocab_size": int(tc["vocab_size"]),
        A + "feed_forward_length": int(tc["intermediate_size"]),
        A + "attention.head_count": int(tc["num_attention_heads"]),
        A + "attention.head_count_kv": int(tc["num_key_value_heads"]),
        A + "attention.head_count_kv_full": int(tc["num_global_key_value_heads"] if tc.get("attention_k_eq_v")
                                                else tc["num_key_value_heads"]),
        A + "attention.key_length": int(tc["head_dim"]),
        A + "attention.key_length_full": int(tc["global_head_dim"]),
        A + "attention.k_eq_v": bool(tc.get("attention_k_eq_v")),
        A + "attention.layer_norm_rms_epsilon": C.f32(tc["rms_norm_eps"]),
        A + "attention.sliding_window": int(tc["sliding_window"]),
        A + "attention.sliding_window_pattern": [k == "sliding_attention" for k in kinds],
        A + "rope.freq_base": C.f32(full_r["rope_theta"]),
        A + "rope.freq_base_swa": C.f32(swa_r["rope_theta"]),
        A + "rope.partial_rotary_factor": C.f32(full_r.get("partial_rotary_factor", 1.0)),
        A + "final_logit_softcapping": C.f32(tc["final_logit_softcapping"]),
        A + "image_token_id": int(c["image_token_id"]),
        "general.file_type": 40,
        "general.quantization_version": 2,
    })
    if tc.get("enable_moe_block"):
        kv.update({A + "expert_count": int(tc["num_experts"]), A + "expert_used_count": int(tc["top_k_experts"]),
                   A + "expert_feed_forward_length": int(tc["moe_intermediate_size"])})
    src = kv_sources(tc)
    if src != list(range(len(src))):   # layers that read an earlier layer's keys and values (E4B): the owner of each layer
        kv[A + "attention.kv_source"] = src
    if tc.get("hidden_size_per_layer_input"):   # per-layer embeddings (E4B): their width, and the token table's scale
        n_ple = int(tc["hidden_size_per_layer_input"])
        kv.update({A + "per_layer_input_length": n_ple, A + "per_layer_embedding_scale": _bf16_value(math.sqrt(n_ple))})
    if drafter is not None:
        dc, dt = drafter.config, _normalize_text_config(drafter.text)
        D = A + "assistant."
        gen_d = drafter.dir / "generation_config.json"
        n_draft = json.loads(gen_d.read_text(encoding="utf-8")).get("num_assistant_tokens", 0) if gen_d.is_file() else 0
        kv.update({
            D + "block_count": int(dt["num_hidden_layers"]),
            D + "embedding_length": int(dt["hidden_size"]),
            D + "feed_forward_length": int(dt["intermediate_size"]),
            D + "attention.head_count": int(dt["num_attention_heads"]),
            D + "attention.sliding_window_pattern": [k == "sliding_attention" for k in dt["layer_types"]],
            D + "draft_tokens": int(n_draft),
        })
        for k in ("head_dim", "global_head_dim", "num_key_value_heads", "num_global_key_value_heads", "sliding_window",
                  "rms_norm_eps"):
            if dt.get(k) != tc.get(k):
                raise S.ConvertError(f"the drafter's {k} ({dt.get(k)}) differs from the model's ({tc.get(k)})")
        if dt.get("rope_parameters") != tc.get("rope_parameters"):
            raise S.ConvertError("the drafter's rope differs from the model's")
    return kv


def _bf16_value(v: float) -> float:
    b = Q.bf16_round(np.array([v], np.float64))[0]
    return float(np.array([int(b) << 16], np.uint32).view(np.float32)[0])
