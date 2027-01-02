"""Read model settings without loading the complete server or materializing duplicate tokenizer arrays."""
import json


def serving_metadata(mf) -> dict:
    """Read settings without materializing another Qwen4 vocabulary when it has its own sections."""
    raw = mf.read("meta")
    sections = ("vocab.json", "merges.txt", "token_type.json", "tokenizer.json")
    if len(raw) >= 1 << 20 and all("tokenizer/" + key in mf.sections for key in sections):
        try:
            from _basalt_compact_bpe import API_VERSION, serving_meta
        except (ImportError, OSError):
            pass
        else:
            selected = serving_meta(raw) if API_VERSION == 4 else None
            if selected is not None:
                return json.loads(selected)
    return json.loads(raw)
