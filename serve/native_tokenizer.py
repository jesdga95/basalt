"""Load the native worker's tokenizer and chat dialect from the first GGUF shard."""
from __future__ import annotations

from pathlib import Path

from serve.models import Dialect, chat_protocol, dialect_for
from serve.models.qwen4 import QWEN4_PROTOCOL
from tools.gguf_reader import GGUFFile
from tools.tokenizer import Tokenizer


class NativeTokenizer(Tokenizer):
    dialect: Dialect
    eos_ids: frozenset[int]


def load_tokenizer(shard: str | Path) -> NativeTokenizer:
    """Read the header once and reject metadata incompatible with the native session."""
    return tokenizer_from_metadata(GGUFFile(shard).metadata)


def tokenizer_from_metadata(md: dict) -> NativeTokenizer:
    if md.get("split.no", 0) != 0:
        raise ValueError("native serving needs the first GGUF shard")
    arch, protocol = md.get("general.architecture"), chat_protocol(md)
    if arch != "qwen4exp" or md.get("tokenizer.ggml.pre") != QWEN4_PROTOCOL or protocol != QWEN4_PROTOCOL:
        raise ValueError("native serving requires a Qwen4 GGUF tokenizer")
    types = md.get("tokenizer.ggml.token_type")
    if not types or len(types) != len(md.get("tokenizer.ggml.tokens", ())):
        raise ValueError("missing or incomplete GGUF token types")
    tok = NativeTokenizer.from_metadata(md)
    tok.dialect = dialect_for(arch, protocol=protocol)
    for tag in (*tok.dialect.stop_texts, *tok.dialect.marked_controls, "<|im_start|>"):
        if tag not in tok.special_tokens or types[tok.ids[tag]] != 3:
            raise ValueError(f"expected GGUF control token {tag}")
    tok.eos_ids = frozenset(tok.ids[tag] for tag in tok.dialect.stop_texts)
    if tok.special_ids.get("tokenizer.ggml.eos_token_id") not in tok.eos_ids:
        raise ValueError("GGUF end-of-sequence token disagrees with the chat dialect")
    return tok
