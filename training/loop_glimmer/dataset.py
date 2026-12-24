"""SFT data for the looped-Glimmer training driver: JSONL -> token ids + assistant mask.

Sources of truth:
  tokenizer/chat_template.jinja in the .basalt pack (the Amuse chat template, rendered with the
      pack's `reasoning_effort`/`current_date` fields)
  tools/tokenizer.py                    the reference byte-level BPE tokenizer (read from the pack)
  plan 2.2-2.3, 3.3                     SFT item shape {prompt, answer, reasoning, ...}; assistant-only
                                        loss; seq 4096 truncation, no mid-answer drops (--drop-truncated)

Each SFT JSONL line carries at least `prompt` and `answer`, optionally `reasoning`
(or `reasoning_content`).  `build_example` renders the prompt with the Amuse chat template as a
user message followed by the assistant turn (the template's `to=self` reasoning message and
`to=user` answer), tokenizes it, and marks every token after the user turn as supervised.  The
batching is packing-free: examples are padded to the batch's longest sequence and padded
positions are masked.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

BOS_TEXT = "<|begin_of_text|>"
DEFAULT_REASONING_EFFORT = "medium"
DEFAULT_CURRENT_DATE = "2026-12-23"


# ---- tokenizer / template from the pack ----------------------------------


class PackTokenizer:
    """The pack's reference tokenizer; `encode` parses the chat template's framing tokens."""

    def __init__(self, tokenizer, bos_token: str = BOS_TEXT):
        self._tok = tokenizer
        self.bos_token = bos_token

    def encode(self, text: str, parse_special: bool = True) -> List[int]:
        return list(self._tok.encode(text, parse_special=parse_special))

    def decode(self, ids: Sequence[int]) -> str:
        return self._tok.decode(list(ids))


def tokenizer_from_pack(pack) -> PackTokenizer:
    """Build the reference tokenizer from a base.BasePack's `meta.gguf_kv` or `tokenizer/` sections."""
    from tools.tokenizer import Tokenizer as _RefTokenizer

    kv = pack.meta.get("gguf_kv", {})
    if "tokenizer.ggml.tokens" in kv and "tokenizer.ggml.merges" in kv:
        return PackTokenizer(_RefTokenizer.from_metadata(kv))
    if "tokenizer/vocab.json" not in pack.model.names():
        raise ValueError("the pack carries neither tokenizer.ggml.tokens nor tokenizer/vocab.json")
    cfg = json.loads(pack.model.read("tokenizer/tokenizer.json"))
    vocab: Dict[str, int] = json.loads(pack.model.read("tokenizer/vocab.json"))
    tokens = [None] * (max(vocab.values()) + 1)
    for tok, i in vocab.items():
        tokens[i] = tok
    if any(t is None for t in tokens):
        raise ValueError("tokenizer/vocab.json has gaps in its ids")
    merges = pack.model.read("tokenizer/merges.txt").decode("utf-8").splitlines()
    types = json.loads(pack.model.read("tokenizer/token_type.json"))
    specials = dict(cfg.get("special_ids") or {})
    return PackTokenizer(
        _RefTokenizer(tokens, merges, types, cfg.get("pre", "qwen35"), specials)
    )


def template_from_pack(pack) -> str:
    """The Amuse chat template stored beside the weights in the .basalt pack."""
    if "tokenizer/chat_template.jinja" not in pack.model.names():
        raise ValueError("the pack has no tokenizer/chat_template.jinja")
    return pack.model.read("tokenizer/chat_template.jinja").decode("utf-8")


def render_chat(
    template: str,
    messages: Sequence[dict],
    *,
    bos_token: str = BOS_TEXT,
    add_generation_prompt: bool = False,
    reasoning_effort: Optional[str] = DEFAULT_REASONING_EFFORT,
    current_date: Optional[str] = DEFAULT_CURRENT_DATE,
) -> str:
    """Render `messages` with the Amuse chat template (text-only; no tools)."""
    import jinja2

    def raise_exception(msg: str):
        raise ValueError(msg)

    def strftime_now(fmt: str) -> str:
        from datetime import datetime
        return datetime.now().strftime(fmt)

    env = jinja2.Environment(autoescape=False)
    tpl = env.from_string(template)
    return tpl.render(
        messages=list(messages),
        bos_token=bos_token,
        add_generation_prompt=add_generation_prompt,
        reasoning_effort=reasoning_effort,
        current_date=current_date,
        tools=None,
        raise_exception=raise_exception,
        strftime_now=strftime_now,
    )


# ---- examples --------------------------------------------------------------


@dataclass
class SFTExample:
    """One tokenized SFT item: `input_ids` and a bool `mask` over the same positions (True = supervised)."""

    input_ids: List[int]
    mask: List[bool]
    source: Dict[str, object]
    truncated: bool = False

    def __len__(self) -> int:
        return len(self.input_ids)

    @property
    def n_supervised(self) -> int:
        return sum(1 for m in self.mask if m)


def load_jsonl(path) -> List[dict]:
    """Read an SFT JSONL file (one object per non-blank line)."""
    out: List[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{lineno}: not JSON: {e}") from e
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{lineno}: a JSONL line must be an object")
            out.append(obj)
    return out


def item_to_messages(item: dict) -> Tuple[List[dict], List[dict]]:
    """(prompt-only messages, full messages) for one SFT item.

    The full form adds the assistant turn: `reasoning` (or `reasoning_content`) as the `to=self`
    message the template renders, `answer` as the `to=user` message.
    """
    if "prompt" not in item or "answer" not in item:
        raise ValueError("an SFT item needs `prompt` and `answer` (optional `reasoning`)")
    reasoning = item.get("reasoning", item.get("reasoning_content", "")) or ""
    prompt_msgs = [{"role": "user", "content": str(item["prompt"])}]
    full_msgs = list(prompt_msgs) + [{"role": "assistant", "content": str(item["answer"])}]
    if reasoning:
        full_msgs[-1]["reasoning_content"] = str(reasoning)
    return prompt_msgs, full_msgs


def build_example(
    item: dict,
    tokenizer,
    template: str,
    *,
    seq_len: int = 4096,
    reasoning_effort: Optional[str] = DEFAULT_REASONING_EFFORT,
    current_date: Optional[str] = DEFAULT_CURRENT_DATE,
    drop_truncated: bool = True,
) -> Optional[SFTExample]:
    """Render, tokenize and mask one item; None when nothing (or no answer) would be supervised.

    The supervised span starts at the first token of the assistant turn: the full render is the
    `add_generation_prompt` prefix plus the assistant messages.  A prefix/target token merge at
    the boundary (the reference tokenizer does not merge across the framing specials) is resolved
    by taking the longest common token prefix.
    """
    prompt_msgs, full_msgs = item_to_messages(item)
    kwargs = dict(bos_token=getattr(tokenizer, "bos_token", BOS_TEXT),
                  reasoning_effort=reasoning_effort, current_date=current_date)
    prefix = render_chat(template, prompt_msgs, add_generation_prompt=True, **kwargs)
    full = render_chat(template, full_msgs, add_generation_prompt=False, **kwargs)
    if not full.startswith(prefix):
        raise ValueError("the chat template rendered a non-prefix for the assistant turn")

    ids_full = tokenizer.encode(full)
    ids_pre = tokenizer.encode(prefix)
    k = 0
    while k < len(ids_pre) and k < len(ids_full) and ids_pre[k] == ids_full[k]:
        k += 1
    mask = [False] * k + [True] * (len(ids_full) - k)

    truncated = len(ids_full) > seq_len
    if truncated:
        if drop_truncated:
            return None
        ids_full, mask = ids_full[:seq_len], mask[:seq_len]
    if not any(mask):
        return None
    source = {key: item.get(key) for key in ("task", "source", "meta") if key in item}
    return SFTExample(input_ids=ids_full, mask=mask, source=source, truncated=truncated)


def build_examples(
    items: Iterable[dict],
    tokenizer,
    template: str,
    *,
    seq_len: int = 4096,
    reasoning_effort: Optional[str] = DEFAULT_REASONING_EFFORT,
    current_date: Optional[str] = DEFAULT_CURRENT_DATE,
    drop_truncated: bool = True,
) -> List[SFTExample]:
    out: List[SFTExample] = []
    for item in items:
        ex = build_example(item, tokenizer, template, seq_len=seq_len,
                           reasoning_effort=reasoning_effort, current_date=current_date,
                           drop_truncated=drop_truncated)
        if ex is not None:
            out.append(ex)
    return out


# ---- packing-free batching -------------------------------------------------


def collate(examples: Sequence[SFTExample], pad_id: int = 0) -> Dict[str, object]:
    """Pad a batch to its longest sequence: input_ids [B, T] int64, mask [B, T] bool, lengths [B]."""
    import torch

    if not examples:
        raise ValueError("collate of an empty batch")
    width = max(len(ex) for ex in examples)
    input_ids = torch.full((len(examples), width), int(pad_id), dtype=torch.long)
    mask = torch.zeros((len(examples), width), dtype=torch.bool)
    lengths = torch.tensor([len(ex) for ex in examples], dtype=torch.long)
    for i, ex in enumerate(examples):
        n = len(ex)
        input_ids[i, :n] = torch.tensor(ex.input_ids, dtype=torch.long)
        mask[i, :n] = torch.tensor(ex.mask, dtype=torch.bool)
    return {"input_ids": input_ids, "mask": mask, "lengths": lengths}


def batches(
    examples: Sequence[SFTExample],
    batch_size: int,
    *,
    shuffle: bool = True,
    seed: int = 0,
    pad_id: int = 0,
) -> Iterator[Dict[str, object]]:
    """Yield collated batches; with `shuffle`, a deterministic permutation per call (reshuffled)."""
    import random

    order = list(range(len(examples)))
    if shuffle:
        random.Random(seed).shuffle(order)
    for start in range(0, len(order), max(1, int(batch_size))):
        chunk = [examples[i] for i in order[start:start + batch_size]]
        yield collate(chunk, pad_id=pad_id)
