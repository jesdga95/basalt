"""Handle only plain token arrays in native code. All other bodies use the normal JSON reader."""
from __future__ import annotations

from serve.handler_body import _json_object


class PackedIds:
    """A typed array retained across model routing without one Python integer per token."""
    __slots__ = ("batch",)

    def __init__(self, batch):
        self.batch = batch

    def decode(self, tokenizer):
        vocab = getattr(tokenizer, "vocabulary", None)
        if vocab is None:
            return tokenizer.decode(self.batch.as_list())
        # Decode once across token boundaries, just like CompactTokenizer.decode.
        return self.batch.join(vocab).decode("utf-8", errors="replace")


def detokenize_body(body: bytes):
    if len(body) >= 4096:
        try:
            from _basalt_compact_bpe import API_VERSION, parse_token_body
        except (ImportError, OSError):
            pass
        else:
            parsed = parse_token_body(body) if API_VERSION == 4 else None
            if parsed is not None:
                model, batch = parsed
                return {"model": model, "tokens": PackedIds(batch)}
    return _json_object(body)


def encode_reply(ids):
    if len(ids) >= 1024:
        try:
            from _basalt_compact_bpe import API_VERSION, token_reply
        except (ImportError, OSError):
            pass
        else:
            if API_VERSION == 4:
                return token_reply(ids)
    return None
